#pragma once

#include "Parser.h"
#include "Compiler.h"
#include "Interpreter.h"

#ifndef MODEL_DEBUG
#define MODEL_DEBUG 1
#endif

class Core
{
public:
	using APointer = Parser::APointer;
	using pointer = Interpreter::pointer;
public:
	Core();
	void setFreeParams(const QHash<QString, ParamInitConfig>& freeParamInitConfigTable);
	void setData(const QHash<QString, Tensor>& dataSet, size_t validsize, size_t batchsize, const QHash<QString, Tensor>& testset);
	void setAst(APointer ast);
	void setObserver(const QHash<QString, Interpreter::ObserveFunction>& func);
	void compile();
	void clearAll();
	void setOutputFunc(std::function<void(const QString&)> func);
	void run();
private:
	Compiler compiler;
	Interpreter interpreter;
	bool isCompile;
	APointer ast;
};