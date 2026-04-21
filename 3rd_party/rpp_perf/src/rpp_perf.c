#include "rpp_perf.h"

/* 在包含标准库头文件之前定义POSIX特性 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include <stdlib.h>
#include <stddef.h>

/* Cross-platform includes */
#ifdef _WIN32
    #include <windows.h>
    #include <process.h>
    #include <direct.h>
    #include <io.h>
    #include <errno.h>
    #include <fcntl.h>
    #define PATH_SEP '\\'
    #define PATH_SEP_STR "\\"
#else
    #include <pthread.h>
    #include <unistd.h>
    #include <time.h>
    #include <sys/time.h>
    #include <sys/stat.h>
    #include <sys/types.h>
    #include <errno.h>
    #include <fcntl.h>
    #include <signal.h>
    #define PATH_SEP '/'
    #define PATH_SEP_STR "/"
#endif

/* Cross-platform thread local storage */
#ifdef _WIN32
    #define THREAD_LOCAL __declspec(thread)
#else
    #define THREAD_LOCAL __thread
#endif

/* Cross-platform mutex, condition variable and once */
#ifdef _WIN32
    typedef CRITICAL_SECTION rpp_perf_mutex_t;
    typedef CONDITION_VARIABLE rpp_perf_cond_t;
    typedef INIT_ONCE rpp_perf_once_t;
    #define RPP_PERF_ONCE_INIT INIT_ONCE_STATIC_INIT
    static inline void rpp_perf_mutex_init(rpp_perf_mutex_t* m) {
        InitializeCriticalSection(m);
    }
    static inline void rpp_perf_mutex_lock(rpp_perf_mutex_t* m) {
        EnterCriticalSection(m);
    }
    static inline void rpp_perf_mutex_unlock(rpp_perf_mutex_t* m) {
        LeaveCriticalSection(m);
    }
    static inline void rpp_perf_mutex_destroy(rpp_perf_mutex_t* m) {
        DeleteCriticalSection(m);
    }
    static inline void rpp_perf_cond_init(rpp_perf_cond_t* c) {
        InitializeConditionVariable(c);
    }
    static inline void rpp_perf_cond_wait(rpp_perf_cond_t* c, rpp_perf_mutex_t* m) {
        SleepConditionVariableCS(c, m, INFINITE);
    }
    /* 带超时的条件变量等待，返回0表示成功，返回非0表示超时 */
    static inline int rpp_perf_cond_wait_timeout(rpp_perf_cond_t* c, rpp_perf_mutex_t* m, uint32_t timeout_sec) {
        DWORD timeout_ms = (timeout_sec > 0) ? (timeout_sec * 1000) : INFINITE;
        BOOL result = SleepConditionVariableCS(c, m, timeout_ms);
        return result ? 0 : (GetLastError() == ERROR_TIMEOUT ? 1 : -1);
    }
    static inline void rpp_perf_cond_signal(rpp_perf_cond_t* c) {
        WakeConditionVariable(c);
    }
    static inline void rpp_perf_cond_destroy(rpp_perf_cond_t* c) {
        (void)c; /* Windows condition variables don't need explicit destruction */
    }
    static BOOL CALLBACK rpp_perf_init_once_callback(PINIT_ONCE InitOnce, PVOID Parameter, PVOID* lpContext) {
        (void)InitOnce;
        (void)lpContext;
        void (*init_func)(void) = (void (*)(void))Parameter;
        if (init_func) {
            init_func();
        }
        return TRUE;
    }
    static inline void rpp_perf_once(rpp_perf_once_t* once, void (*init_func)(void)) {
        PVOID lpContext = NULL;
        InitOnceExecuteOnce(once, rpp_perf_init_once_callback, (PVOID)init_func, &lpContext);
    }
#else
    typedef pthread_mutex_t rpp_perf_mutex_t;
    typedef pthread_cond_t rpp_perf_cond_t;
    typedef pthread_once_t rpp_perf_once_t;
    #define RPP_PERF_ONCE_INIT PTHREAD_ONCE_INIT
    static inline void rpp_perf_mutex_init(rpp_perf_mutex_t* m) {
        pthread_mutex_init(m, NULL);
    }
    static inline void rpp_perf_mutex_lock(rpp_perf_mutex_t* m) {
        pthread_mutex_lock(m);
    }
    static inline void rpp_perf_mutex_unlock(rpp_perf_mutex_t* m) {
        pthread_mutex_unlock(m);
    }
    static inline void rpp_perf_mutex_destroy(rpp_perf_mutex_t* m) {
        pthread_mutex_destroy(m);
    }
    static inline void rpp_perf_cond_init(rpp_perf_cond_t* c) {
        pthread_cond_init(c, NULL);
    }
    static inline void rpp_perf_cond_wait(rpp_perf_cond_t* c, rpp_perf_mutex_t* m) {
        pthread_cond_wait(c, m);
    }
    /* 带超时的条件变量等待，返回0表示成功，返回非0表示超时 */
    static inline int rpp_perf_cond_wait_timeout(rpp_perf_cond_t* c, rpp_perf_mutex_t* m, uint32_t timeout_sec) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += timeout_sec;
        int result = pthread_cond_timedwait(c, m, &ts);
        return (result == ETIMEDOUT) ? 1 : ((result == 0) ? 0 : -1);
    }
    static inline void rpp_perf_cond_signal(rpp_perf_cond_t* c) {
        pthread_cond_signal(c);
    }
    static inline void rpp_perf_cond_destroy(rpp_perf_cond_t* c) {
        pthread_cond_destroy(c);
    }
    static inline void rpp_perf_once(rpp_perf_once_t* once, void (*init_func)(void)) {
        pthread_once(once, init_func);
    }
#endif

/* ----------------------------------------------------------------------------
 * Design notes:
 * - 支持多 window：每个 window 有独立的事件缓冲区和 tracing 文件
 * - 事件采集只在开启 trace window 时工作（避免运行时开销）
 * - 全局事件缓冲区用一个 mutex 保护；线程局部缓冲区用 TLS 降低锁竞争
 * - 输出为 Chrome Trace Event JSON（.trace），可直接用 Perfetto/Chrome 导入
 * - 支持长时间记录：使用循环缓冲区和定期刷新机制
 * - 使用后台写入线程进行异步写入，避免阻塞主线程
 * ---------------------------------------------------------------------------- */

typedef enum {
    RPP_PERF_EVT_B = 'B', /* Duration begin */
    RPP_PERF_EVT_E = 'E', /* Duration end */
    RPP_PERF_EVT_C = 'C', /* Counter */
} rpp_perf_evt_type_e;

typedef struct {
    char name[RPP_PERF_NAME_SIZE];
    char cat[RPP_PERF_CAT_SIZE]; /* "file:line" */
    rpp_perf_evt_type_e ph;
    uint64_t ts_us;
    uint32_t pid;
    uint64_t tid;
    uint64_t value;  /* for counter */
} rpp_perf_event_t;

/* Window 结构体：每个 window 有独立的状态 */
#define RPP_PERF_MAX_WINDOWS 32
#define RPP_PERF_MAX_EVENTS 65536
#define RPP_PERF_WRITE_BATCH_SIZE 4096
#define RPP_PERF_FLUSH_THRESHOLD (RPP_PERF_MAX_EVENTS / 2)

typedef struct {
    uint32_t window_id;
    char name[64];
    uint32_t remaining;
    rpp_perf_event_t events[RPP_PERF_MAX_EVENTS];
    uint32_t event_count;
    uint32_t event_write_pos;
    int pending_write;
    int active; /* 是否激活 */
} rpp_perf_window_t;

/* 全局状态 */
static rpp_perf_mutex_t g_mu;
static rpp_perf_cond_t g_write_cond;
static int g_mu_initialized = 0;
static int g_cond_initialized = 0;
static rpp_perf_once_t g_once = RPP_PERF_ONCE_INIT;
static char g_trace_dir[512] = {0};
static int g_shutdown = 0;
static int g_write_thread_running = 0;
#ifdef _WIN32
static HANDLE g_write_thread_handle = NULL;
#else
static pthread_t g_write_thread = 0;
#endif

/* Window 管理 */
static rpp_perf_window_t g_windows[RPP_PERF_MAX_WINDOWS];
static uint32_t g_window_mask = 0;

/* Simple thread-name map (fixed, linear scan) */
#define RPP_PERF_MAX_THREAD_NAMES 256
typedef struct {
    uint64_t tid;
    char name[32];
} rpp_perf_thread_name_t;
static rpp_perf_thread_name_t g_thread_names[RPP_PERF_MAX_THREAD_NAMES];
static uint32_t g_thread_name_count = 0;

/* TLS: 线程局部存储，用于跟踪当前线程的活动 window */
static THREAD_LOCAL uint32_t g_tls_active_window_id = 0;

/* TLS batch buffer */
#define RPP_PERF_TLS_BATCH 128
static THREAD_LOCAL rpp_perf_event_t g_tls_events[RPP_PERF_TLS_BATCH];
static THREAD_LOCAL uint32_t g_tls_count = 0;

/* 前向声明 */
static void write_trace_file_batch(uint32_t window_id, const char* window_name, 
                                   const rpp_perf_event_t* events, 
                                   uint32_t count, int append,
                                   const rpp_perf_thread_name_t* thread_names_snapshot, 
                                   uint32_t thread_name_count_snapshot);
static void write_trace_file_locked(uint32_t window_id, const char* window_name);
void rpp_perf_flush_on_exit(void);

/* 查找 window */
static rpp_perf_window_t* find_window_locked(uint32_t window_id)
{
    rpp_perf_window_t* window = NULL;
    if (g_window_mask & (0x01 << (window_id - 1)))
    {
        window = &g_windows[window_id - 1];
    }
    return window;
}

/* 获取当前线程的活动 window */
static rpp_perf_window_t* get_active_window_locked(void)
{
    uint32_t window_id = g_tls_active_window_id;
    if (window_id == 0) {
        /* 如果没有设置活动 window，返回 NULL（不再自动使用第一个活动的 window） */
        return NULL;
    }
    return find_window_locked(window_id);
}

/* 后台写入线程函数 */
#ifdef _WIN32
static DWORD WINAPI write_thread_func(LPVOID arg)
#else
static void* write_thread_func(void* arg)
#endif
{
    (void)arg;
    
    for (;;) {
        rpp_perf_mutex_lock(&g_mu);
        
        /* 查找有待写入数据的 window */
        rpp_perf_window_t* window_to_write = NULL;
        for (uint32_t i = 0; i < RPP_PERF_MAX_WINDOWS; i++) {
            if (g_windows[i].active && g_windows[i].event_count > 0) {
                /* 在关闭状态下，忽略remaining和pending_write限制，强制写入所有剩余数据 */
                if (g_shutdown) {
                    window_to_write = &g_windows[i];
                    break;
                }
                /* 正常状态下，需要pending_write标志且remaining > 0 */
                if (g_windows[i].pending_write && g_windows[i].remaining > 0) {
                    window_to_write = &g_windows[i];
                    break;
                }
            }
        }
        
        /* 如果没有待写入数据，等待信号或关闭信号 */
        if (!window_to_write) {
            if (g_shutdown) {
                /* 在关闭状态下，如果没有找到待写入数据，直接退出 */
                g_write_thread_running = 0;
                rpp_perf_mutex_unlock(&g_mu);
                break;
            }
            /* 使用带超时的等待，默认超时5秒，避免死等 */
            int wait_result = rpp_perf_cond_wait_timeout(&g_write_cond, &g_mu, 5);
            if (wait_result == 1) {
                /* 超时 */
                printf("[rpp_perf] Write thread wait timeout (5s), no pending data\n");
            }
            rpp_perf_mutex_unlock(&g_mu);
            continue;
        }
        
        /* 准备写入数据 */
        uint32_t write_count = window_to_write->event_count;
        if (write_count > RPP_PERF_WRITE_BATCH_SIZE) {
            write_count = RPP_PERF_WRITE_BATCH_SIZE;
        }
        
        /* 复制需要写入的事件和线程名映射（避免长时间持锁） */
        rpp_perf_event_t* events_to_write = (rpp_perf_event_t*)malloc(write_count * sizeof(rpp_perf_event_t));
        rpp_perf_thread_name_t* thread_names_snapshot = NULL;
        uint32_t thread_name_count_snapshot = 0;
        uint32_t window_id = window_to_write->window_id;
        char window_name[64];
        (void)snprintf(window_name, sizeof(window_name), "%s", window_to_write->name);
        
        if (events_to_write) {
            uint32_t start_pos = (window_to_write->event_count == RPP_PERF_MAX_EVENTS) ? 
                                 window_to_write->event_write_pos : 0;
            for (uint32_t i = 0; i < write_count; i++) {
                uint32_t idx = (start_pos + i) % RPP_PERF_MAX_EVENTS;
                events_to_write[i] = window_to_write->events[idx];
            }
            
            /* 复制线程名映射快照 */
            if (g_thread_name_count > 0) {
                thread_names_snapshot = (rpp_perf_thread_name_t*)malloc(
                    g_thread_name_count * sizeof(rpp_perf_thread_name_t));
                if (thread_names_snapshot) {
                    for (uint32_t i = 0; i < g_thread_name_count; i++) {
                        thread_names_snapshot[i] = g_thread_names[i];
                    }
                    thread_name_count_snapshot = g_thread_name_count;
                } else {
                    printf("[rpp_perf] Failed to allocate thread name snapshot memory, thread name mapping will not be used\n");
                }
            }
            
            /* 更新 window 缓冲区状态 */
            if (write_count >= window_to_write->event_count) {
                window_to_write->event_count = 0;
                window_to_write->event_write_pos = 0;
                window_to_write->pending_write = 0;
            } else {
                /* 部分写入，更新位置 */
                window_to_write->event_write_pos = (start_pos + write_count) % RPP_PERF_MAX_EVENTS;
                window_to_write->event_count -= write_count;
                window_to_write->pending_write = (window_to_write->event_count > 0) ? 1 : 0;
            }
            
            /* append逻辑：尝试追加模式（如果文件已存在）
             * 注意：write_trace_file_batch会处理文件不存在的情况，自动降级为写入模式
             * 如果event_count > 0，说明还有事件要写，文件应该已经存在，应该append
             * 如果event_count == 0，说明这是最后一次写入，文件可能已经存在，也应该append */
            int append = 1;
            
            rpp_perf_mutex_unlock(&g_mu);
            
            /* 执行实际的文件写入（不持锁，传递线程名快照） */
            write_trace_file_batch(window_id, window_name, events_to_write, write_count, append,
                                   thread_names_snapshot, thread_name_count_snapshot);
            
            free(events_to_write);
            if (thread_names_snapshot) {
                free(thread_names_snapshot);
            }
            
            rpp_perf_mutex_lock(&g_mu);
        } else {
            /* 内存分配失败，直接写入全部数据 */
            printf("[rpp_perf] Memory allocation failed, using synchronous write mode\n");
            window_to_write->pending_write = 0;
            rpp_perf_mutex_unlock(&g_mu);
            write_trace_file_locked(window_id, window_name);
            rpp_perf_mutex_lock(&g_mu);
        }
        
        rpp_perf_mutex_unlock(&g_mu);
    }
    
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

/* 启动后台写入线程 */
static void start_write_thread(void)
{
    if (g_write_thread_running) return;
    
#ifdef _WIN32
    HANDLE hThread = CreateThread(NULL, 0, write_thread_func, NULL, 0, NULL);
    if (hThread) {
        g_write_thread_handle = hThread;
        g_write_thread_running = 1;
    } else {
        printf("[rpp_perf] Failed to create write thread\n");
    }
#else
    if (pthread_create(&g_write_thread, NULL, write_thread_func, NULL) == 0) {
        g_write_thread_running = 1;
    } else {
        printf("[rpp_perf] Failed to create write thread\n");
    }
#endif
}

static void rpp_perf_init_once(void)
{
    if (!g_mu_initialized) {
        rpp_perf_mutex_init(&g_mu);
        g_mu_initialized = 1;
    }
    if (!g_cond_initialized) {
        rpp_perf_cond_init(&g_write_cond);
        g_cond_initialized = 1;
    }
    /* 启动后台写入线程 */
    start_write_thread();
    /* 注册进程退出时的清理函数 */
    atexit(rpp_perf_flush_on_exit);
}

static uint64_t now_us(void)
{
#ifdef _WIN32
    FILETIME ft;
    ULARGE_INTEGER uli;
    // GetSystemTimeAsFileTime(&ft); // Precision: 1ms ~ 15.6ms 
    GetSystemTimePreciseAsFileTime(&ft); // Precision: 100ns
    uli.LowPart = ft.dwLowDateTime;
    uli.HighPart = ft.dwHighDateTime;
    return uli.QuadPart / 10;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (uint64_t)tv.tv_sec * 1000000ULL + (uint64_t)tv.tv_usec;
#endif
}

static uint32_t get_pid(void)
{
#ifdef _WIN32
    return (uint32_t)_getpid();
#else
    return (uint32_t)getpid();
#endif
}

uint64_t rpp_perf_thread_self(void)
{
#ifdef _WIN32
    return (uint64_t)GetCurrentThreadId();
#else
    return (uint64_t)pthread_self();
#endif
}

static const char* default_trace_dir(void)
{
    if (g_trace_dir[0] != '\0') {
        return g_trace_dir;
    }
#ifdef _WIN32
    return "C:\\temp\\rpp_perf";
#else
    return "/tmp/rpp_perf";
#endif
}

/* Cross-platform directory creation */
static int mkdir_recursive(const char* path)
{
    char tmp[512];
    char* p = NULL;
    size_t len;
    int result = 0;

    if (!path || path[0] == '\0') {
        return -1;
    }

    snprintf(tmp, sizeof(tmp), "%s", path);
    len = strlen(tmp);
    if (len == 0) {
        return -1;
    }
    
    /* Normalize path separators on Windows */
#ifdef _WIN32
    for (p = tmp; *p; p++) {
        if (*p == '/') {
            *p = '\\';
        }
    }
    p = tmp;
#endif

    /* Remove trailing separator */
    if (tmp[len - 1] == PATH_SEP) {
        tmp[len - 1] = 0;
        len--;
    }

    /* Handle Windows drive letters (C:, D:, etc.) */
#ifdef _WIN32
    if (len >= 2 && tmp[1] == ':') {
        p = tmp + 3;
    } else {
        p = tmp + 1;
    }
#else
    p = tmp + 1;
#endif

    for (; *p; p++) {
        if (*p == PATH_SEP) {
            *p = 0;
#ifdef _WIN32
            if (_access(tmp, 0) != 0) {
                result = _mkdir(tmp);
                if (result != 0) {
                    int err = errno;
                    if (err != EEXIST && err != EACCES) {
                        return -1;
                    }
                }
            }
#else
            if (access(tmp, F_OK) != 0) {
                result = mkdir(tmp, 0755);
                if (result != 0) {
                    int err = errno;
                    if (err != EEXIST) {
                        return -1;
                    }
                }
            }
#endif
            *p = PATH_SEP;
        }
    }

#ifdef _WIN32
    if (_access(tmp, 0) != 0) {
        result = _mkdir(tmp);
        if (result != 0) {
            int err = errno;
            if (err != EEXIST && err != EACCES) {
                return -1;
            }
        }
    }
#else
    if (access(tmp, F_OK) != 0) {
        result = mkdir(tmp, 0755);
        if (result != 0) {
            int err = errno;
            if (err != EEXIST) {
                return -1;
            }
        }
    }
#endif

    return 0;
}

static void flush_tls_locked(rpp_perf_window_t* window)
{
    if (g_tls_count == 0 || !window) return;
    
    for (uint32_t i = 0; i < g_tls_count; i++) {
        /* Use circular buffer for long-term recording */
        if (window->event_write_pos < RPP_PERF_MAX_EVENTS) {
            window->events[window->event_write_pos] = g_tls_events[i];
            window->event_write_pos++;
            if (window->event_count < RPP_PERF_MAX_EVENTS) {
                window->event_count++;
            }
        } else {
            /* Wrap around - overwrite oldest events */
            window->event_write_pos = 0;
            window->events[window->event_write_pos] = g_tls_events[i];
            window->event_write_pos++;
            if (window->event_count < RPP_PERF_MAX_EVENTS) {
                window->event_count++;
            }
        }
    }
    g_tls_count = 0;
}

static const char* thread_name_locked(uint64_t tid, char* buf, size_t buf_sz)
{
    /* 确保 buf 被初始化为 0 */
    if (buf && buf_sz > 0) {
        buf[0] = '\0';
    }
    for (uint32_t i = 0; i < g_thread_name_count; i++) {
        if (g_thread_names[i].tid == tid) {
            /* 确保返回的字符串是有效的 */
            if (g_thread_names[i].name && g_thread_names[i].name[0] != '\0') {
                return g_thread_names[i].name;
            }
        }
    }
    (void)snprintf(buf, buf_sz, "thread_%" PRIu64, tid);
    return buf;
}

/* JSON转义函数（流式写入，避免大字符串） */
static void escape_json_to_file(FILE* fp, const char* s)
{
    if (!fp) return;
    if (!s) {
        /* 如果字符串为 NULL，写入空字符串 */
        return;
    }
    /* 安全地遍历字符串，确保不会读取未初始化的内存 */
    for (const char* p = s; *p != '\0'; p++) {
        switch (*p) {
            case '"':  fputs("\\\"", fp); break;
            case '\\': fputs("\\\\", fp); break;
            case '\b': fputs("\\b", fp); break;
            case '\f': fputs("\\f", fp); break;
            case '\n': fputs("\\n", fp); break;
            case '\r': fputs("\\r", fp); break;
            case '\t': fputs("\\t", fp); break;
            default: {
                if ((unsigned char)*p < 0x20) {
                    fprintf(fp, "\\u%04X", (unsigned char)*p);
                } else {
                    fputc(*p, fp);
                }
                break;
            }
        }
    }
}

/* 文件锁保护（跨平台） */
static int lock_file(FILE* fp)
{
#ifdef _WIN32
    int fd = _fileno(fp);
    if (fd < 0) return -1;
    HANDLE hFile = (HANDLE)_get_osfhandle(fd);
    if (hFile == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED overlapped = {0};
    if (!LockFileEx(hFile, LOCKFILE_EXCLUSIVE_LOCK, 0, 0, 0xFFFFFFFF, &overlapped)) {
        return -1;
    }
    return 0;
#else
    int fd;
    extern int fileno(FILE *);
    fd = fileno(fp);
    if (fd < 0) return -1;
    struct flock lock;
    lock.l_type = F_WRLCK;
    lock.l_whence = SEEK_SET;
    lock.l_start = 0;
    lock.l_len = 0;
    return fcntl(fd, F_SETLKW, &lock);
#endif
}

static int unlock_file(FILE* fp)
{
#ifdef _WIN32
    int fd = _fileno(fp);
    if (fd < 0) return -1;
    HANDLE hFile = (HANDLE)_get_osfhandle(fd);
    if (hFile == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED overlapped = {0};
    if (!UnlockFileEx(hFile, 0, 0xFFFFFFFF, 0, &overlapped)) {
        return -1;
    }
    return 0;
#else
    int fd;
    extern int fileno(FILE *);
    fd = fileno(fp);
    if (fd < 0) return -1;
    struct flock lock;
    lock.l_type = F_UNLCK;
    lock.l_whence = SEEK_SET;
    lock.l_start = 0;
    lock.l_len = 0;
    return fcntl(fd, F_SETLK, &lock);
#endif
}

/* 跨平台文件截断函数 */
static int truncate_file(FILE* fp, long size)
{
#ifdef _WIN32
    int fd = _fileno(fp);
    if (fd < 0) return -1;
    return _chsize(fd, size);
#else
    int fd;
    extern int fileno(FILE *);
    fd = fileno(fp);
    if (fd < 0) return -1;
    return ftruncate(fd, size);
#endif
}

/* 获取线程名（使用快照，用于异步写入） */
static const char* thread_name_from_snapshot(uint64_t tid, char* buf, size_t buf_sz,
                                             const rpp_perf_thread_name_t* snapshot, uint32_t snapshot_count)
{
    /* 确保 buf 被初始化为 0 */
    if (buf && buf_sz > 0) {
        buf[0] = '\0';
    }
    if (snapshot) {
        for (uint32_t i = 0; i < snapshot_count; i++) {
            if (snapshot[i].tid == tid) {
                /* 确保返回的字符串是有效的 */
                if (snapshot[i].name && snapshot[i].name[0] != '\0') {
                    return snapshot[i].name;
                }
            }
        }
    }
    (void)snprintf(buf, buf_sz, "thread_%" PRIu64, tid);
    return buf;
}

/* 生成唯一的文件名（包含 window_id） */
static void make_trace_file_path(char* path, size_t path_sz, uint32_t window_id, const char* window_name)
{
    const char* dir = default_trace_dir();
    char safe_name[64];
    (void)snprintf(safe_name, sizeof(safe_name), "%s", window_name ? window_name : "trace");
    /* 确保文件名安全（移除特殊字符） */
    for (char* p = safe_name; *p; p++) {
        if (*p == '/' || *p == '\\' || *p == ':' || *p == '*' || *p == '?' || 
            *p == '"' || *p == '<' || *p == '>' || *p == '|') {
            *p = '_';
        }
    }
#ifdef _WIN32
    (void)snprintf(path, path_sz, "%s\\%s_%u_%09u.trace", dir, safe_name, window_id, (unsigned)get_pid());
#else
    (void)snprintf(path, path_sz, "%s/%s_%u_%09u.trace", dir, safe_name, window_id, (unsigned)get_pid());
#endif
}

/* 健壮地查找文件末尾的 JSON 数组结束符位置（跳过空白字符） */
static long find_json_array_end(FILE* fp)
{
    fseek(fp, 0, SEEK_END);
    long file_size = ftell(fp);
    if (file_size == 0) {
        return -1; /* 空文件 */
    }
    
    /* 从文件末尾向前查找，跳过空白字符 */
    long pos = file_size - 1;
    long bracket_pos = -1;
    
    while (pos >= 0) {
        fseek(fp, pos, SEEK_SET);
        int c = fgetc(fp);
        if (c == EOF) {
            break;
        }
        
        if (c == ']') {
            bracket_pos = pos;
            break; /* 找到了 ']'，停止查找 */
        } else if (c == '\n' || c == '\r' || c == ' ' || c == '\t') {
            /* 跳过空白字符，继续向前查找 */
            pos--;
            continue;
        } else {
            /* 遇到非空白字符且不是 ']'，说明格式可能有问题 */
            break;
        }
    }
    
    return bracket_pos; /* 返回 ']' 的位置，如果没找到返回 -1 */
}

/* 分批写入事件到文件（异步写入，不持锁） */
static void write_trace_file_batch(uint32_t window_id, const char* window_name, 
                                   const rpp_perf_event_t* events, 
                                   uint32_t count, int append,
                                   const rpp_perf_thread_name_t* thread_names_snapshot, 
                                   uint32_t thread_name_count_snapshot)
{
    if (count == 0 && !append) return;

    const char* dir = default_trace_dir();
    if (mkdir_recursive(dir) != 0) {
        printf("[rpp_perf] Failed to create directory: %s\n", dir);
        return;
    }

    char path[512];
    make_trace_file_path(path, sizeof(path), window_id, window_name);

    FILE* fp = NULL;
    int need_init_json = 0;
    
    if (append) {
        /* 尝试以读写模式打开，如果文件不存在则用写入模式创建 */
        fp = fopen(path, "r+");
        if (!fp) {
            /* 文件不存在，使用写入模式创建新文件 */
            fp = fopen(path, "w");
            if (!fp) {
                printf("[rpp_perf] Failed to open file: %s\n", path);
                return;
            }
            /* 文件是新创建的，需要初始化 JSON */
            need_init_json = 1;
            append = 0;
        }
    } else {
        fp = fopen(path, "w");
        if (!fp) {
            printf("[rpp_perf] Failed to create file: %s\n", path);
            return;
        }
        need_init_json = 1;
    }

    /* 获取文件锁 */
    if (lock_file(fp) != 0) {
        printf("[rpp_perf] Failed to acquire file lock: %s\n", path);
        fclose(fp);
        return;
    }

    /* 如果是追加模式，需要读取现有内容并修改 */
    if (append) {
        long bracket_pos = find_json_array_end(fp);
        if (bracket_pos >= 0) {
            /* 找到了 ']' 或 ']\n'，截断到该位置并添加逗号 */
            truncate_file(fp, bracket_pos);
            fseek(fp, 0, SEEK_END);
            fputc(',', fp);
        } else {
            /* 没有找到有效的 JSON 数组结束符，检查文件是否为空或格式错误 */
            fseek(fp, 0, SEEK_END);
            long file_size = ftell(fp);
            if (file_size == 0) {
                /* 空文件，需要初始化 JSON */
                need_init_json = 1;
            } else {
                /* 文件存在但格式可能有问题，尝试修复：先添加逗号 */
                fseek(fp, 0, SEEK_END);
                /* 检查最后一个字符，如果不是逗号，添加逗号 */
                if (file_size > 0) {
                    fseek(fp, -1, SEEK_END);
                    int last_char = fgetc(fp);
                    if (last_char != ',' && last_char != '[') {
                        fseek(fp, 0, SEEK_END);
                        fputc(',', fp);
                    } else if (last_char == '[') {
                        /* 文件以 '[' 开头但没有内容，这是正常的初始状态 */
                        fseek(fp, 0, SEEK_END);
                    } else {
                        /* 已经是逗号，不需要添加 */
                        fseek(fp, 0, SEEK_END);
                    }
                }
            }
        }
    }
    
    /* 如果需要初始化 JSON，写入起始部分 */
    if (need_init_json) {
        fputs("[", fp);
        fprintf(fp, "{\"name\":\"TraceStart\",\"ph\":\"i\",\"ts\":%" PRIu64 ",\"pid\":0}", now_us());
        if (count > 0) {
            fputc(',', fp);
        }
    }

    /* 流式写入事件（避免大字符串） */
    for (uint32_t i = 0; i < count; i++) {
        const rpp_perf_event_t* e = &events[i];
        char tid_buf[32];
        const char* tid_name = thread_name_from_snapshot(e->tid, tid_buf, sizeof(tid_buf),
                                                         thread_names_snapshot, thread_name_count_snapshot);

        fputc('{', fp);
        fputs("\"name\":\"", fp);
        escape_json_to_file(fp, e->name);
        fputs("\",\"cat\":\"", fp);
        escape_json_to_file(fp, e->cat);
        fprintf(fp, "\",\"ph\":\"%c\",\"ts\":%" PRIu64 ",\"pid\":%u,\"tid\":\"", 
                (char)e->ph, e->ts_us, e->pid);
        escape_json_to_file(fp, tid_name ? tid_name : "");
        fputc('"', fp);
        
        if (e->ph == RPP_PERF_EVT_C) {
            fprintf(fp, ",\"args\":{\"value\":%" PRIu64 "}", e->value);
        }
        
        fputc('}', fp);
        if (i < count - 1) {
            fputc(',', fp);
        }
    }

    /* 写入 JSON 数组结束符 */
    fputs("]\n", fp);
    
    /* 确保数据写入磁盘 */
    fflush(fp);
    
    printf("[rpp_perf] Trace file written: %s (event count: %u)\n", path, count);
    unlock_file(fp);
    fclose(fp);
}

/* 同步写入全部事件（用于进程退出时） */
static void write_trace_file_locked(uint32_t window_id, const char* window_name)
{
    rpp_perf_window_t* window = find_window_locked(window_id);
    if (!window || window->event_count == 0) return;

    const char* dir = default_trace_dir();
    if (mkdir_recursive(dir) != 0) {
        printf("[rpp_perf] Failed to create directory: %s\n", dir);
        window->event_count = 0;
        window->event_write_pos = 0;
        return;
    }

    char path[512];
    make_trace_file_path(path, sizeof(path), window_id, window_name);

    FILE* fp = fopen(path, "r+");
    int need_init_json = 0;
    
    if (!fp) {
        /* 文件不存在，创建新文件 */
        fp = fopen(path, "w");
        if (!fp) {
            printf("[rpp_perf] Failed to create file: %s\n", path);
            window->event_count = 0;
            window->event_write_pos = 0;
            return;
        }
        need_init_json = 1;
    }

    /* 获取文件锁 */
    if (lock_file(fp) != 0) {
        printf("[rpp_perf] Failed to acquire file lock: %s\n", path);
        fclose(fp);
        window->event_count = 0;
        window->event_write_pos = 0;
        return;
    }

    /* 检查文件是否已有内容 */
    if (!need_init_json) {
        long bracket_pos = find_json_array_end(fp);
        if (bracket_pos >= 0) {
            /* 找到了 ']' 或 ']\n'，截断到该位置并添加逗号 */
            truncate_file(fp, bracket_pos);
            fseek(fp, 0, SEEK_END);
            fputc(',', fp);
        } else {
            /* 没有找到有效的 JSON 数组结束符，检查文件是否为空或格式错误 */
            fseek(fp, 0, SEEK_END);
            long file_size = ftell(fp);
            if (file_size == 0) {
                /* 空文件，需要初始化 JSON */
                need_init_json = 1;
            } else {
                /* 文件存在但格式可能有问题，尝试修复：先添加逗号 */
                fseek(fp, 0, SEEK_END);
                /* 检查最后一个字符，如果不是逗号，添加逗号 */
                if (file_size > 0) {
                    fseek(fp, -1, SEEK_END);
                    int last_char = fgetc(fp);
                    if (last_char != ',' && last_char != '[') {
                        fseek(fp, 0, SEEK_END);
                        fputc(',', fp);
                    } else if (last_char == '[') {
                        /* 文件以 '[' 开头但没有内容，这是正常的初始状态 */
                        fseek(fp, 0, SEEK_END);
                    } else {
                        /* 已经是逗号，不需要添加 */
                        fseek(fp, 0, SEEK_END);
                    }
                }
            }
        }
    }
    
    /* 如果需要初始化 JSON，写入起始部分 */
    if (need_init_json) {
        fputs("[", fp);
        fprintf(fp, "{\"name\":\"TraceStart\",\"ph\":\"i\",\"ts\":%" PRIu64 ",\"pid\":0}", now_us());
        if (window->event_count > 0) {
            fputc(',', fp);
        }
    }

    /* Write events in order (handle circular buffer) */
    uint32_t start_pos = (window->event_count == RPP_PERF_MAX_EVENTS) ? 
                         window->event_write_pos : 0;
    uint32_t count = window->event_count;
    
    for (uint32_t i = 0; i < count; i++) {
        uint32_t idx = (start_pos + i) % RPP_PERF_MAX_EVENTS;
        const rpp_perf_event_t* e = &window->events[idx];
        char tid_buf[32];
        const char* tid_name = thread_name_locked(e->tid, tid_buf, sizeof(tid_buf));

        fputc('{', fp);
        fputs("\"name\":\"", fp);
        escape_json_to_file(fp, e->name);
        fputs("\",\"cat\":\"", fp);
        escape_json_to_file(fp, e->cat);
        fprintf(fp, "\",\"ph\":\"%c\",\"ts\":%" PRIu64 ",\"pid\":%u,\"tid\":\"", 
                (char)e->ph, e->ts_us, e->pid);
        escape_json_to_file(fp, tid_name ? tid_name : "");
        fputc('"', fp);
        
        if (e->ph == RPP_PERF_EVT_C) {
            fprintf(fp, ",\"args\":{\"value\":%" PRIu64 "}", e->value);
        }
        
        fputc('}', fp);
        if (i < count - 1) {
            fputc(',', fp);
        }
    }
    
    /* 写入 JSON 数组结束符 */
    fputs("]\n", fp);
    
    /* 确保数据写入磁盘 */
    fflush(fp);
    
    unlock_file(fp);
    fclose(fp);
    
    printf("[rpp_perf] Trace file written: %s (event count: %u)\n", path, window->event_count);
    window->event_count = 0;
    window->event_write_pos = 0;
}

static void maybe_flush_window_locked(rpp_perf_window_t* window)
{
    if (!window || window->remaining == 0) return;
    if (window->event_count < RPP_PERF_FLUSH_THRESHOLD) return;
    /* 达到一定量触发异步写入（避免数组满） */
    window->pending_write = 1;
    rpp_perf_cond_signal(&g_write_cond);
}

static void push_event(rpp_perf_event_t e)
{
    rpp_perf_once(&g_once, rpp_perf_init_once);

    rpp_perf_mutex_lock(&g_mu);
    rpp_perf_window_t* window = get_active_window_locked();
    if (!window || window->remaining == 0) {
        rpp_perf_mutex_unlock(&g_mu);
        return;
    }
    rpp_perf_mutex_unlock(&g_mu);

    g_tls_events[g_tls_count++] = e;
    if (g_tls_count < RPP_PERF_TLS_BATCH) return;

    rpp_perf_mutex_lock(&g_mu);
    window = get_active_window_locked();
    if (window && window->remaining > 0) {
        flush_tls_locked(window);
        if (window->event_count > 0) {
            window->pending_write = 1;
        }
        maybe_flush_window_locked(window);
    }
    rpp_perf_mutex_unlock(&g_mu);
}

uint32_t rpp_perf_add_trace_window(const char* name, uint32_t event_count)
{
#ifndef ENABLE_PERFETTO_TRACE
    return 0;
#endif
    rpp_perf_once(&g_once, rpp_perf_init_once);
    rpp_perf_mutex_lock(&g_mu);
    
    /* 查找空闲的 window slot 或创建新的 */
    rpp_perf_window_t* window = NULL;
    for (uint32_t i = 0; i < RPP_PERF_MAX_WINDOWS; i++) {
        if (!g_windows[i].active) {
            window = &g_windows[i];
            window->window_id = i + 1;
            break;
        }
    }
    
    if (!window) {
        printf("[rpp_perf] Maximum window limit (%u) reached, cannot create new window\n", RPP_PERF_MAX_WINDOWS);
        rpp_perf_mutex_unlock(&g_mu);
        return 0; /* 失败：达到最大 window 数 */
    }
    
    /* 初始化 window */
    (void)snprintf(window->name, sizeof(window->name), "%s", name ? name : "trace");
    window->remaining = event_count;
    window->event_count = 0;
    window->event_write_pos = 0;
    window->pending_write = 0;
    window->active = 1;
    g_window_mask |= (0x01 << (window->window_id - 1));
    
    /* 总是将新创建的 window 设置为当前线程的活动 window */
    g_tls_active_window_id = window->window_id;
    
    uint32_t window_id = window->window_id;
    printf("[rpp_perf] Trace window: %s (window id: %u,event count: %u)\n", window->name, window->window_id, window->remaining);
    rpp_perf_mutex_unlock(&g_mu);
    return window_id;
}

uint32_t rpp_perf_remove_trace_window(uint32_t window_id)
{
#ifndef ENABLE_PERFETTO_TRACE
    return 0;
#endif
    if (window_id > RPP_PERF_MAX_WINDOWS)
    {
        printf("[rpp_perf] Invalide window id (%u) occured, cannot remove window\n", window_id);
    }
    
    rpp_perf_once(&g_once, rpp_perf_init_once);
    rpp_perf_mutex_lock(&g_mu);
    
    /* 查找要回收的window */
    rpp_perf_window_t* window = find_window_locked(window_id);
    if (!window) {
        printf("[rpp_perf] Failed to remove trace window: window id %u does not exist or is not active\n", window_id);
        rpp_perf_mutex_unlock(&g_mu);
        return 0;
    }
    
    /* 如果当前线程的活动window是这个window，清除活动标记 */
    if (g_tls_active_window_id == window_id) {
        g_tls_active_window_id = 0;
    }
    
    /* 刷新当前线程的TLS缓冲区到window */
    if (g_tls_count > 0) {
        flush_tls_locked(window);
    }
    
    // /* 如果window中有未写入的事件，触发写入 */
    // if (window->event_count > 0) {
    //     window->pending_write = 1;
    //     rpp_perf_cond_signal(&g_write_cond);
    // }
    
    /* 标记window为非激活 */
    write_trace_file_locked(window->window_id, window->name);
    window->active = 0;
    g_window_mask &= ~(0x01 << (window->window_id - 1));
    printf("[rpp_perf] Trace window removed: %s (window id: %u)\n", window->name, window_id);
    rpp_perf_mutex_unlock(&g_mu);
    return window_id;
}

void rpp_perf_set_active_window(uint32_t window_id)
{
#ifndef ENABLE_PERFETTO_TRACE
    return;
#endif
    rpp_perf_once(&g_once, rpp_perf_init_once);
    rpp_perf_mutex_lock(&g_mu);
    rpp_perf_window_t* window = find_window_locked(window_id);
    if (window && window->active) {
        g_tls_active_window_id = window_id;
    } else {
        printf("[rpp_perf] Failed to set active window: window ID %u does not exist or is not active\n", window_id);
    }
    rpp_perf_mutex_unlock(&g_mu);
}

void rpp_perf_set_trace_dir(const char* dir)
{
#ifndef ENABLE_PERFETTO_TRACE
    return;
#endif
    if (!dir) return;
    rpp_perf_once(&g_once, rpp_perf_init_once);
    rpp_perf_mutex_lock(&g_mu);
    (void)snprintf(g_trace_dir, sizeof(g_trace_dir), "%s", dir);
    rpp_perf_mutex_unlock(&g_mu);
}

void rpp_perf_set_thread_name(uint64_t thread_id, const char* name)
{
#ifndef ENABLE_PERFETTO_TRACE
    return;
#endif
    if (!thread_id || !name) return;
    rpp_perf_once(&g_once, rpp_perf_init_once);

    rpp_perf_mutex_lock(&g_mu);
    for (uint32_t i = 0; i < g_thread_name_count; i++) {
        if (g_thread_names[i].tid == thread_id) {
            (void)snprintf(g_thread_names[i].name, sizeof(g_thread_names[i].name), "%s", name);
            rpp_perf_mutex_unlock(&g_mu);
            return;
        }
    }
    if (g_thread_name_count < RPP_PERF_MAX_THREAD_NAMES) {
        g_thread_names[g_thread_name_count].tid = thread_id;
        (void)snprintf(g_thread_names[g_thread_name_count].name, sizeof(g_thread_names[g_thread_name_count].name), "%s", name);
        g_thread_name_count++;
    } else {
        printf("[rpp_perf] Maximum thread name limit (%u) reached, cannot add new thread name\n", RPP_PERF_MAX_THREAD_NAMES);
    }
    rpp_perf_mutex_unlock(&g_mu);
}

static void cat_buf(char* out, size_t out_sz, const char* file, int line)
{
    const char* filename = file ? file : "?";
    /* Extract filename from path (handle both '/' and '\' separators) */
    const char* last_sep = strrchr(filename, '/');
    if (!last_sep) {
        last_sep = strrchr(filename, '\\');
    }
    if (last_sep) {
        filename = last_sep + 1;
    }
    (void)snprintf(out, out_sz, "%s:%d", filename, line);
}

rpp_perf_scope_t rpp_perf_trace_function(const char* func, const char* file, int line)
{
    return rpp_perf_trace_scope(func, file, line);
}

rpp_perf_scope_t rpp_perf_trace_scope(const char* name, const char* file, int line)
{
    rpp_perf_scope_t s;
#ifndef ENABLE_PERFETTO_TRACE
    return s;
#endif
    snprintf(s.name, sizeof(s.name), "%s", name ? name : "");
    cat_buf(s.cat, sizeof(s.cat), file, line);
    s.pid = get_pid();
    s.tid = rpp_perf_thread_self();
    s.start_ts_us = now_us();
    s.active = 1;

    rpp_perf_event_t e = {0};
    snprintf(e.name, sizeof(e.name), "%s", s.name);
    snprintf(e.cat, sizeof(e.cat), "%s", s.cat);
    e.ph = RPP_PERF_EVT_B;
    e.ts_us = s.start_ts_us;
    e.pid = s.pid;
    e.tid = s.tid;
    e.value = 0;
    push_event(e);
    return s;
}

void rpp_perf_trace_value_u64(const char* name, uint64_t value, const char* file, int line)
{
#ifndef ENABLE_PERFETTO_TRACE
    return;
#endif
    rpp_perf_event_t e = {0};
    snprintf(e.name, sizeof(e.name), "%s", name ? name : "");
    cat_buf(e.cat, sizeof(e.cat), file, line);
    e.ph = RPP_PERF_EVT_C;
    e.ts_us = now_us();
    e.pid = get_pid();
    e.tid = rpp_perf_thread_self();
    e.value = value;
    push_event(e);
}

void rpp_perf_scope_end(rpp_perf_scope_t* scope)
{
#ifndef ENABLE_PERFETTO_TRACE
    return;
#endif
    if (!scope || !scope->active) return;
    scope->active = 0;

    rpp_perf_event_t e = {0};
    snprintf(e.name, sizeof(e.name), "%s", scope->name);
    snprintf(e.cat, sizeof(e.cat), "%s", scope->cat);
    e.ph = RPP_PERF_EVT_E;
    e.ts_us = now_us();
    e.pid = scope->pid;
    e.tid = scope->tid;
    e.value = 0;
    push_event(e);

    /* 递减窗口计数并在归零时落盘 */
    rpp_perf_once(&g_once, rpp_perf_init_once);
    rpp_perf_mutex_lock(&g_mu);
    rpp_perf_window_t* window = get_active_window_locked();
    if (window && window->remaining > 0) {
        flush_tls_locked(window);
        window->remaining--;
        if (window->remaining == 0) {
            /* 窗口结束，触发最终写入 */
            if (window->event_count > 0) {
                window->pending_write = 1;
                rpp_perf_cond_signal(&g_write_cond);
            }
        } else if (window->event_count > 0) {
            window->pending_write = 1;
            rpp_perf_cond_signal(&g_write_cond);
        }
    }
    rpp_perf_mutex_unlock(&g_mu);
}

/* 进程退出时的清理函数 */
void rpp_perf_flush_on_exit(void)
{
#ifndef ENABLE_PERFETTO_TRACE
    return;
#endif
    if (!g_mu_initialized) return;
    
    rpp_perf_mutex_lock(&g_mu);
    
    /* 标记关闭，停止接受新事件 */
    g_shutdown = 1;
    
    /* 刷新当前线程的 TLS 缓冲区到对应的 window */
    if (g_tls_count > 0) {
        rpp_perf_window_t* window = get_active_window_locked();
        if (window && window->active) {
            /* 即使 window->remaining 为 0，也要刷新 TLS 缓冲区，确保所有数据都被写入 */
            flush_tls_locked(window);
            if (window->event_count > 0) {
                window->pending_write = 1;
            }
        }
    }
    
    /* 刷新所有 window 的剩余数据 */
    for (uint32_t i = 0; i < RPP_PERF_MAX_WINDOWS; i++) {
        if (g_windows[i].active) {
            if (g_windows[i].event_count > 0) {
                g_windows[i].pending_write = 1;
            }
        }
    }
    
    /* 触发所有待写入的 window */
    rpp_perf_cond_signal(&g_write_cond);
    
    rpp_perf_mutex_unlock(&g_mu);
    
    /* 等待后台线程完成写入 */
    if (g_write_thread_running) {
#ifdef _WIN32
        if (g_write_thread_handle != NULL) {
            /* 等待线程完成，最多等待5秒 */
            DWORD wait_result = WaitForSingleObject(g_write_thread_handle, 5000);
            if (wait_result == WAIT_OBJECT_0) {
                CloseHandle(g_write_thread_handle);
                g_write_thread_handle = NULL;
                g_write_thread_running = 0;
            } else if (wait_result == WAIT_TIMEOUT) {
                printf("[rpp_perf] Wait for write thread completion timeout (5s)\n");
                /* 超时后强制关闭句柄，避免资源泄漏 */
                CloseHandle(g_write_thread_handle);
                g_write_thread_handle = NULL;
                g_write_thread_running = 0;
            }
        }
#else
        if (g_write_thread != 0) {
            /* 等待线程完成 */
            /* 由于已经设置了 g_shutdown 标志并发送了信号，线程应该很快退出 */
            void* thread_result = NULL;
            int result = pthread_join(g_write_thread, &thread_result);
            if (result == 0) {
                g_write_thread = 0;
                g_write_thread_running = 0;
            } else {
                printf("[rpp_perf] Failed to wait for write thread completion: %d\n", result);
                /* 如果 join 失败，尝试 detach 线程，避免资源泄漏 */
                if (result == ESRCH || result == EINVAL) {
                    pthread_detach(g_write_thread);
                    g_write_thread = 0;
                    g_write_thread_running = 0;
                }
            }
        }
#endif
    }
    
    /* 如果后台线程未完成，同步写入剩余数据 */
    rpp_perf_mutex_lock(&g_mu);
    for (uint32_t i = 0; i < RPP_PERF_MAX_WINDOWS; i++) {
        if (g_windows[i].active && g_windows[i].event_count > 0) {
            uint32_t window_id = g_windows[i].window_id;
            const char* window_name = g_windows[i].name;
            rpp_perf_mutex_unlock(&g_mu);
            write_trace_file_locked(window_id, window_name);
            rpp_perf_mutex_lock(&g_mu);
        }
    }
    rpp_perf_mutex_unlock(&g_mu);
}
