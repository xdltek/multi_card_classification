#ifndef RPPRT_SAMPLES_CJSON_HELPER_H
#define RPPRT_SAMPLES_CJSON_HELPER_H

#include <string>
#include <memory>
#include <sstream>

#include "cJSON.h"

static std::string get_string_value(const cJSON *json_ptr, const std::string &item_name, const std::string &default_value)
{
    // DON'T delete the 'item_ptr'
    cJSON* item_ptr = cJSON_GetObjectItem(json_ptr, item_name.c_str());
    if (item_ptr == nullptr)
    {
        return default_value;
    }
    return item_ptr->valuestring;
}

static bool get_bool_value(const cJSON *json_ptr, const std::string &item_name, bool default_value)
{
    // DON'T delete the 'item_ptr'
    cJSON* item_ptr = cJSON_GetObjectItem(json_ptr, item_name.c_str());
    if (item_ptr == nullptr)
    {
        return default_value;
    }
    return cJSON_IsTrue(item_ptr);
}

static bool get_bool_value(const cJSON *json_ptr, const std::string &item_name)
{
    return get_bool_value(json_ptr, item_name, false);
}

static int get_int_value(const cJSON *json_ptr, const std::string &item_name, int default_value)
{
    // DON'T delete the 'item_ptr'
    cJSON* item_ptr = cJSON_GetObjectItem(json_ptr, item_name.c_str());
    if (item_ptr == nullptr)
    {
        return default_value;
    }
    return item_ptr->valueint;
}

static bool get_string_array(const cJSON *json_ptr, const std::string &item_name, std::vector<std::string>& vector_to_fill)
{
    vector_to_fill.clear();

    // DON'T delete the 'item_ptr'
    cJSON* item_ptr = cJSON_GetObjectItem(json_ptr, item_name.c_str());
    if (item_ptr == nullptr)
    {
        return true;
    }

    if (!cJSON_IsArray(item_ptr))
    {
        return false;
    }

    int size = cJSON_GetArraySize(item_ptr);
    for(int i = 0; i < size; i++)
    {
        // DON'T delete the 'sub_item_ptr'
        cJSON* sub_item_ptr = cJSON_GetArrayItem(item_ptr, i);
        vector_to_fill.emplace_back(sub_item_ptr->valuestring);
    }
    return true;
}

static bool get_float_array(const cJSON *json_ptr, const std::string &item_name, std::vector<float>& vector_to_fill)
{
    vector_to_fill.clear();

    // DON'T delete the 'item_ptr'
    cJSON* item_ptr = cJSON_GetObjectItem(json_ptr, item_name.c_str());
    if (item_ptr == nullptr)
    {
        return true;
    }

    if (!cJSON_IsArray(item_ptr))
    {
        return false;
    }

    int size = cJSON_GetArraySize(item_ptr);
    for(int i = 0; i < size; i++)
    {
        // DON'T delete the 'sub_item_ptr'
        cJSON* sub_item_ptr = cJSON_GetArrayItem(item_ptr, i);
        vector_to_fill.emplace_back(sub_item_ptr->valuedouble);
    }
    return true;
}

static bool get_int_array(const cJSON *json_ptr, const std::string &item_name, std::vector<int>& vector_to_fill)
{
    vector_to_fill.clear();

    // DON'T delete the 'item_ptr'
    cJSON* item_ptr = cJSON_GetObjectItem(json_ptr, item_name.c_str());
    if (item_ptr == nullptr)
    {
        return true;
    }

    if (!cJSON_IsArray(item_ptr))
    {
        return false;
    }

    int size = cJSON_GetArraySize(item_ptr);
    for(int i = 0; i < size; i++)
    {
        // DON'T delete the 'sub_item_ptr'
        cJSON* sub_item_ptr = cJSON_GetArrayItem(item_ptr, i);
        vector_to_fill.emplace_back(sub_item_ptr->valuedouble);
    }
    return true;
}

#endif //RPPRT_SAMPLES_CJSON_HELPER_H
