#pragma once

#include "Parser.h"
#include "Compiler.h"
#include "Interpreter.h"

#ifndef MODEL_DEBUG
#define MODEL_DEBUG
#endif

class Core
{
public:
	using pointer = Interpreter::pointer;
public:
	Core() :isCompile(false) {}
	void setData(const QPair<Graph, QHash<QString, GPointer>>& data,
		const QString& optName, const QHash<QString, QString>& lossConfig,
		const QHash<QString, Matrix> dataSet, size_t epochs, const QStringList& portNameList,
		size_t validsize, size_t batchsize) {
		parser.setData(data, optName, lossConfig, epochs, portNameList);
		interpreter.setDataSet(dataSet, validsize, batchsize);
	}
	void setObserver() {
		auto func = [](const QHash<QString, pointer>& observeList) -> void {
			// for loss
			for (auto iter = observeList.begin(); iter != observeList.end(); ++iter) {
				auto& name = iter.key();
				if (name.endsWith("_loss")) {
					double value = iter.value()->getValue().toDouble();
					auto batchcntiter = observeList.find("batch_cnt");
					assert(batchcntiter.value()->getType() == MType::Int);
					int batch_cnt = batchcntiter.value()->getValue().toInt();
					value /= batch_cnt;
					QString info = QString("loss: %1").arg(value);
					std::cout << info.toStdString() << std::endl;
				}
				else if (name.endsWith("_real")) {
					auto rawname = name.chopped(5);
					auto predobj = observeList[rawname];
					assert(predobj->getType() == MType::Matrix);
					Matrix pred = *((MatrixObject*)predobj.get())->matrix_ptr();
					assert(iter.value()->getType() == MType::Matrix);
					Matrix real = *((MatrixObject*)iter.value().get())->matrix_ptr();

					bool* result = launchOneHotAndCompare(pred.data_gpu(), real.data_gpu(), real.rows(), real.cols());
					int cnt = 0;
					for (int i = 0; i < real.rows(); i++)
						if (result[i]) cnt++;
					QString info = QString("acc: %1").arg((double)cnt / real.rows());
					std::cout << info.toStdString() << std::endl;
					delete[] result;
				}
			}
		};
		interpreter.setObserveFunction(func);
	}
	void compile() {
		clearAll();
		auto ast = parser.parse();
		compiler.setAST(ast);
		compiler.compileAST();
		isCompile = true;
#ifdef MODEL_DEBUG
		ast->print();
		for (const auto& code : compiler.getCodes()) {
			std::cout << code.toString().toStdString() << std::endl;
		}
#endif
	}
	void clearAll() {
		compiler.clear();
		interpreter.clear();
		isCompile = false;
	}
	void run() {
		if (!isCompile) compile();
		setObserver();
		interpreter.setCode(compiler.getCodes());
		interpreter.run();
	}
private:
	Parser parser;
	Compiler compiler;
	Interpreter interpreter;
	bool isCompile;
};