#include "ParseJson.h"

bool ParseJson::readJsonFile(const string &fileName, const string &filetype = "json")
{
	string::size_type idx;
	idx = fileName.find(".json");
	if (idx == string::npos)
	{
		cout << "please input a json file" << endl;
		return false;
	}
	ifstream srcFile(fileName.c_str());
	if (!srcFile.is_open())
	{
		cout << "open json file error! Check the dir of json file..." << endl;
		return false;
	}
	stringstream fileBuf;
	fileBuf << srcFile.rdbuf();
	string strFileBuf = fileBuf.str();

	if (!filetype.compare("json"))
	{
		return parseJsonFile(strFileBuf.c_str());
	}
	else if (!filetype.compare("onnx"))
	{
		return parseOnnxFile(strFileBuf.c_str());
	}

    return true;
}

bool ParseJson::parseJsonFile(const char *str)
{
	cJSON *pJson = cJSON_Parse(str);
	if (pJson == NULL)
	{
		cout << "parse json file fail! Check the format of json file... " << endl;
		return false;
	}

	// parse input info
	cJSON *pInput = cJSON_GetObjectItem(pJson, "input");
	if (nullptr == pInput)
	{
		cout << "parse input failed..." << endl;
		return false;
	}

	parseJsonItem(pInput, "model", m_jsonInfo.model);
	parseJsonItem(pInput, "image", m_jsonInfo.image);
	parseJsonItem(pInput, "channel", m_jsonInfo.channel);
	parseJsonItem(pInput, "width", m_jsonInfo.width);
	parseJsonItem(pInput, "height", m_jsonInfo.height);

	string strDir = "";
	parseJsonItem(pInput, "model_dir", strDir);
	m_jsonInfo.data_dir.push_back(strDir);

	strDir = "";
	parseJsonItem(pInput, "image_dir", strDir);
	m_jsonInfo.data_dir.push_back(strDir);

	/*cJSON* pCalibration_table = cJSON_GetObjectItem(pInput, "calibration_table");
	if (nullptr == pCalibration_table)
	{
		cout << "parse calibration_table failed..." << endl;
		return false;
	}
	parseJsonItem(pCalibration_table, "data_file", m_jsonInfo.data_file);
	parseJsonItem(pCalibration_table, "labels_file", m_jsonInfo.labels_file);*/

	// parse preprocessing info
	parseJsonItem(pJson, "preprocessing", m_jsonInfo.preprocess);

	// parse infer info
	cJSON *pInfer = cJSON_GetObjectItem(pJson, "infer");
	if (nullptr == pInfer)
	{
		cout << "parse infer failed..." << endl;
		return false;
	}
	parseJsonItem(pInfer, "batch_size", m_jsonInfo.batch_size);
	parseJsonItem(pInfer, "precision", m_jsonInfo.precision);
	parseJsonItem(pInfer, "verbose", m_jsonInfo.verbose);
    parseJsonItem(pInfer, "calibrator_table", m_jsonInfo.calibrator_table);
	parseJsonItem(pInfer, "loop_count", m_jsonInfo.loop_count);  //add for loop_count 20230504

	// parse output info
	cJSON *pOutput = cJSON_GetObjectItem(pJson, "output");
	if (nullptr == pOutput)
	{
		cout << "parse output failed..." << endl;
		return false;
	}
	parseJsonItem(pOutput, "reference_file", m_jsonInfo.reference_file);
	parseJsonItem(pOutput, "output_parser", m_jsonInfo.output_parser);
	strDir = "";
	parseJsonItem(pOutput, "reference_dir", strDir);
	m_jsonInfo.data_dir.push_back(strDir);

	cJSON_Delete(pJson);
	return true;
}

bool ParseJson::parseOnnxFile(const char *str)
{
	cJSON *pJson = cJSON_Parse(str);
	if (pJson == NULL)
	{
		cout << "parse json file fail! Check the format of json file... " << endl;
		return false;
	}

	parseJsonItem(pJson, "flag", m_onnxInfo.precision);
	// parseJsonItem(pJson, "input_name", m_onnxInfo.in_name);
	parseJsonItem(pJson, "input_batch", m_onnxInfo.batch_size);
	parseJsonItem(pJson, "input_label", m_onnxInfo.image_label);
	parseJsonItem(pJson, "input_model", m_onnxInfo.model);
	parseJsonItem(pJson, "input_image", m_onnxInfo.image);
	parseJsonItem(pJson, "input_quantize", m_onnxInfo.image_quantize);
	parseJsonItem(pJson, "input_reference", m_onnxInfo.reference_file);
	parseJsonItem(pJson, "output_ort", m_onnxInfo.out_ort);
	parseJsonItem(pJson, "output_trt", m_onnxInfo.out_trt);
	// parseJsonItem(pJson, "output_name", m_onnxInfo.out_name);

	cJSON_Delete(pJson);
	return true;
}

bool ParseJson::parseJsonItem(const cJSON *pJson, const string &strItemName, string &strInfo)
{
	cJSON *pItem = cJSON_GetObjectItem(pJson, strItemName.c_str());
	if (nullptr == pItem)
	{
		cout << "parse " << strItemName << "failed..." << endl;
		return false;
	}
	strInfo = pItem->valuestring;
	return true;
}

bool ParseJson::parseJsonItem(const cJSON *pJson, const string &strItemName, int &iInfo)
{
	cJSON *pItem = cJSON_GetObjectItem(pJson, strItemName.c_str());
	if (nullptr == pItem)
	{
		cout << "parse " << strItemName << "failed..." << endl;
		return false;
	}
	iInfo = pItem->valueint;
	return true;
}

bool ParseJson::parseJsonItem(const cJSON *pJson, const string &strItemName, bool &bInfo)
{
	cJSON *pItem = cJSON_GetObjectItem(pJson, strItemName.c_str());
	if (nullptr == pItem)
	{
		cout << "parse " << strItemName << "failed..." << endl;
		return false;
	}
	bInfo = pItem->valueint;
	return true;
}
