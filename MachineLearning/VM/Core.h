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
		const QHash<QString, Matrix> dataSet) {
		parser.setData(data, optName, lossConfig);
		this->dataSet = dataSet;
	}
	void compile() {
		clearAll();
		auto astlist = parser.parse();
		compiler.setAST(astlist);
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
private:
	Parser parser;
	Compiler compiler;
	Interpreter interpreter;
	QHash<QString, Matrix> dataSet;
	bool isCompile;
};