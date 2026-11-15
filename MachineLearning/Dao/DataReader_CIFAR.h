#pragma once

#include "Matrix.h"
#include "SuperParam.h"
#include <qdir.h>
#include <qfile.h>
#include <iostream>

// Reads the CIFAR-10-style binary release: every record is
// 1 byte label + 3 * 32 * 32 bytes of uint8 pixels (R, G, B planes).
// CIFAR-100 uses the same layout with 100 fine classes.
class DataReader_CIFAR {
public:
	explicit DataReader_CIFAR(const size_t numClasses = 10,
		const QString& dataDir = cfg::cifarDatasetDir)
		: numClasses(numClasses), dataDir(dataDir) {}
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

private:
	size_t numClasses;
	QString dataDir;
};
