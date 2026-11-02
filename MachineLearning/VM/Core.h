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
	using APointer = Parser::APointer;
	using pointer = Interpreter::pointer;
public:
	Core() :isCompile(false) {}
	void setData(const QHash<QString, Matrix> dataSet, size_t validsize, size_t batchsize) {
		interpreter.setDataSet(dataSet, validsize, batchsize);
	}
	void setAst(APointer ast) { this->ast = ast; }
	void setObserver(const QHash<QString, Interpreter::ObserveFunction>& func) {
		interpreter.setObserveFunction(func);
	}
	void compile() {
		clearAll();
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
	Compiler compiler;
	Interpreter interpreter;
	bool isCompile;
	APointer ast;
};