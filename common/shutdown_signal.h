#ifndef DEMOS_CPP_DEMOS_COMMON_SHUTDOWN_SIGNAL_H_
#define DEMOS_CPP_DEMOS_COMMON_SHUTDOWN_SIGNAL_H_

#include <csignal>
#include <cstdlib>
#include <unistd.h>

namespace sandbox_shutdown {
namespace detail {

inline void handle_signal(int) noexcept
{
    static constexpr char kSignalExitMessage[] =
            "azurengine demo received a termination signal, exiting with failure\n";
    ::write(STDERR_FILENO, kSignalExitMessage, sizeof(kSignalExitMessage) - 1);
    ::_Exit(EXIT_FAILURE);
}

} // namespace detail

inline void install_signal_handlers() noexcept
{
    std::signal(SIGTERM, detail::handle_signal);
    std::signal(SIGSEGV, detail::handle_signal);
    std::signal(SIGINT, detail::handle_signal);
    std::signal(SIGABRT, detail::handle_signal);
    std::signal(SIGFPE, detail::handle_signal);
}

} // namespace sandbox_shutdown

#endif // DEMOS_CPP_DEMOS_COMMON_SHUTDOWN_SIGNAL_H_
