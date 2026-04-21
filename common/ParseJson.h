#pragma once
#include "cJSON.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
using namespace std;


struct JsonInfo
{
	string	model;			//! onnx name
	string	image;			//! image name
	string  data_file;		//! calibration table data file	
	string  labels_file;	//! calibration table labels file
	string	preprocess;		
	int		batch_size;
	string	precision;
	bool	verbose;
	string  reference_file;		//! reference file name
	string	output_parser;
	vector<string>	data_dir;	//! file dir
	int width;
    int height;
    int channel;
    string calibrator_table;
	int loop_count; // ! infer loop count  //add for loop_count 20230504
};

struct OnnxInfo : public JsonInfo
{
	string in_name;
	string image_label;
	string image_quantize;
	string out_trt;
	string out_ort;
	string out_name;
};

//! \class ParseJson
//! \brief parse json file,get json file information 
class ParseJson
{
public:


	//! \name readJsonFile(const string& fileName)
	//! \brief read json file by giving file name
	//! \param fileName: json file name,including file dir
	bool readJsonFile(const string &fileName, const string &filetype);


	//! \name getJsoninfo()
	//! \brief get json information
	//! \return JsonInfo: struct,including json information
	JsonInfo getJsoninfo() { return m_jsonInfo; }
	OnnxInfo getOnnxinfo() { return m_onnxInfo; }

public:
    //! \name parseJsonItem(const cJSON* pJson, const string& strItemName, string& strInfo)
    //! \brief parse json item,the related content is saved to strInfo
    //! \param pJson: json pointer
    //! \param strItemName: item name
    //! \param strInfo: sting, save parsed item info
    //! \return bool: true-succeed,false-failed
    bool parseJsonItem(const cJSON* pJson, const string& strItemName, string& strInfo);

    //! \name parseJsonItem(const cJSON* pJson, const string& strItemName, string& strInfo)
    //! \brief parse json item,the related content is saved to strInfo
    //! \param pJson: json pointer
    //! \param strItemName: item name
    //! \param iInfo: int, save parsed item info
    //! \return bool: true-succeed,false-failed
    bool parseJsonItem(const cJSON* pJson, const string& strItemName, int& iInfo);

    //! \name parseJsonItem(const cJSON* pJson, const string& strItemName, string& strInfo)
    //! \brief parse json item,the related content is saved to strInfo
    //! \param pJson: json pointer
    //! \param strItemName: item name
    //! \param bInfo: bool, save parsed item info
    //! \return bool: true-succeed,false-failed
    bool parseJsonItem(const cJSON* pJson, const string& strItemName, bool& bInfo);
private:

	//! \name parseJsonFile(const char* str)
	//! \brief parse json file,the related content is saved to JsonInfo struct
	//! \param str: json data stream
	//! \return bool: true-succeed,false-failed
	bool parseJsonFile(const char* str);

	//! \name parseJsonFile(const char* str)
	//! \brief parse json file,the related content is saved to JsonInfo struct
	//! \param str: json data stream
	//! \return bool: true-succeed,false-failed
	bool parseOnnxFile(const char* str);

private:

	JsonInfo	m_jsonInfo;		//!strcut,to save json info
	OnnxInfo	m_onnxInfo;		//!strcut,to save json info
};

