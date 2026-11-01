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
		size_t validsize, size_t batchsize, const QHash<InsertPoint, Parser::APointer>& hooks) {
		parser.setData(data, optName, lossConfig, epochs, portNameList, hooks);
		interpreter.setDataSet(dataSet, validsize, batchsize);
	}
	void setObserver(Interpreter::ObserveFunction func) {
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
		interpreter.setCode(compiler.getCodes());
		interpreter.run();
	}
private:
	Parser parser;
	Compiler compiler;
	Interpreter interpreter;
	bool isCompile;
};