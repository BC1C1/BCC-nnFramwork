#pragma once

#include "Parser.h"
#include "Compiler.h"
#include "Interpreter.h"

class Core
{
public:
	Core() :isCompile(false) {}
	void setData(const QPair<Graph, QHash<QString, GPointer>>& data,
		const QString& optName, const QHash<QString, QString>& lossConfig,
		const QHash<QString, Matrix> dataSet, size_t epochs) {
		parser.setData(data, optName, lossConfig, epochs);
		this->dataSet = dataSet;
	}
	void compile() {
		clearAll();
		auto ast = parser.parse();
		compiler.setAST(ast);
		compiler.compileAST();
		isCompile = true;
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
	void setGlobalData(size_t epochs) {

	}
private:
	Parser parser;
	Compiler compiler;
	Interpreter interpreter;
	QHash<QString, Matrix> dataSet;
	bool isCompile;
};