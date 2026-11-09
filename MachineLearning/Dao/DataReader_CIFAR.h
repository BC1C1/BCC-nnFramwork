#pragma once

#include "Matrix.h"
#include "SuperParam.h"
#include <qdir.h>
#include <qfile.h>
#include <iostream>

class DataReader_CIFAR {
public:
	void readAll() {
		readTrain();
		readTest();
	}
	void readTrain();
	void readTest();

	Tensor trainData;
	Tensor trainLabel;
	Tensor testData;
	Tensor testLabel;
};