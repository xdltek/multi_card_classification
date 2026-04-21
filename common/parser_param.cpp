#include <iostream>
#include "logging.h"
#include "parser_param.h"


bool ParserParams(samplesCommon::ModelSampleParams& params, int argc, char* argv[])
{
    for (int i = 1; i < argc; ++i)
    {
//        if (!strncmp(argv[i], "--loop=", 7))
//        {
//            params.loops = std::atol(argv[i] + 7);
//        }
//        else
        if (!strncmp(argv[i], "--check", 7))
        {
            params.check_inf_nan = true;
        }
        else if (!strncmp(argv[i], "--opt_path=", 11))
        {
            params.model_config = argv[i] + 11;
        }
        else if (!strncmp(argv[i], "--image_count=", 14))
        {
            params.image_count = std::atol(argv[i] + 14);
        }
        else
        {
            sample::LOG_ERROR()  << "Invalid Argument: " << argv[i] << std::endl;
            return false;
        }
    }
    return true;

}
