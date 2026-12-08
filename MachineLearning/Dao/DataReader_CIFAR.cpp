#include "DataReader_CIFAR.h"

void DataReader_CIFAR::readTrain()
{
	const size_t batchSize = 10000;
	const size_t bodySize = 3 * 32 * 32;
	const size_t classes = numClasses;
	trainData = Tensor(batchSize * 5, bodySize);
	trainLabel = Tensor(batchSize * 5, classes);
	float* trainLabelRawData = new float[5 * batchSize * classes]();
	float* trainBodyRowData = new float[5 * batchSize * bodySize];
	QString rootDir = QString::fromUtf8(PROJECT_ROOT_DIR);
	QString dir = QDir(rootDir).filePath(this->dataDir);
	for (size_t batch = 1; batch <= 5; batch++) {
		QString fileName = QString("data_batch_%1.bin").arg(batch);
		QString path = QDir(dir).filePath(fileName);

		QFile file(path);
		if (!file.open(QIODevice::ReadOnly)) {
			std::cout << "cannot open " << path.toStdString() << std::endl;
			continue;
		}
		QByteArray array = file.readAll();
		file.close();
		qint64 expectedSize = (qint64)batchSize * (bodySize + 1);
		if (array.size() != expectedSize) {
			std::cout << "bad size: " << array.size()
				<< ", expected: " << expectedSize << std::endl;
			continue;
		}
		size_t sampleBase = (batch - 1) * batchSize;

		for (size_t n = 0; n < batchSize; n++) {
			size_t recordOffset = n * (bodySize + 1);
			size_t globalSample = sampleBase + n;

			// label
			int l = static_cast<unsigned char>(array[(int)recordOffset]);
			trainLabelRawData[globalSample * classes + l] = 1.0f;

			// body
			for (size_t i = 0; i < bodySize; i++) {
				size_t offset = recordOffset + 1 + i;
				float d = static_cast<float>(static_cast<unsigned char>(array[(int)offset]));
				trainBodyRowData[globalSample * bodySize + i] = d / 255.0f;
			}
		}
	}
	cudaMemcpyAsync(trainData.data_gpu(), trainBodyRowData, sizeof(float) * bodySize * batchSize * 5, cudaMemcpyHostToDevice, getStream());
	cudaMemcpyAsync(trainLabel.data_gpu(), trainLabelRawData, sizeof(float) * classes * batchSize * 5, cudaMemcpyHostToDevice, getStream());
	delete[] trainLabelRawData; delete[] trainBodyRowData;
	trainData = trainData.view({ trainData.dim(0), 3, 32, 32 });
	std::cout << "data for train is ready" << std::endl;
}

void DataReader_CIFAR::readTest()
{
	const size_t batchSize = 10000;
	const size_t bodySize = 3 * 32 * 32;
	const size_t classes = numClasses;

	testData = Tensor(batchSize, bodySize);
	testLabel = Tensor(batchSize, classes);
	QString rootDir = QString::fromUtf8(PROJECT_ROOT_DIR);
	QString dir = QDir(rootDir).filePath(this->dataDir);
	QString path = QDir(dir).filePath("test_batch.bin");
	QFile file(path);
	if (!file.open(QIODevice::ReadOnly)) {
		std::cout << "cannot open " << path.toStdString() << std::endl;
		return;
	}
	QByteArray array = file.readAll();
	file.close();

	qint64 expectedSize = (qint64)batchSize * (bodySize + 1);
	if (array.size() != expectedSize) {
		std::cout << "bad size: " << array.size()
			<< ", expected: " << expectedSize << std::endl;
		return;
	}

	float* labelRaw = new float[batchSize * classes]();
	float* bodyRaw = new float[batchSize * bodySize];

	for (size_t n = 0; n < batchSize; n++) {
		size_t recordOffset = n * (bodySize + 1);
		int l = static_cast<unsigned char>(array[(int)recordOffset]);
		labelRaw[n * classes + l] = 1.0f;

		for (size_t i = 0; i < bodySize; i++) {
			size_t offset = recordOffset + 1 + i;
			float d = static_cast<float>(
				static_cast<unsigned char>(array[(int)offset]));
			bodyRaw[n * bodySize + i] = d / 255.0f;
		}
	}

	cudaMemcpyAsync(testData.data_gpu(), bodyRaw,
		sizeof(float) * batchSize * bodySize,
		cudaMemcpyHostToDevice, getStream());
	cudaMemcpyAsync(testLabel.data_gpu(), labelRaw,
		sizeof(float) * batchSize * classes,
		cudaMemcpyHostToDevice, getStream());

	delete[] labelRaw;
	delete[] bodyRaw;
	testData = testData.view({ testData.dim(0), 3, 32, 32 });
	std::cout << "data for test is ready" << std::endl;
}
