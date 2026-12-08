#include "Core.h"

Core::Core() :isCompile(false) {}

void Core::setFreeParams(const QHash<QString, ParamInitConfig>& freeParamInitConfigTable)
{
	interpreter.setFreeParams(freeParamInitConfigTable);
}

void Core::setData(const QHash<QString, Tensor>& dataSet, 
	size_t validsize, size_t batchsize, const QHash<QString, Tensor>& testset) {
	interpreter.setDataSet(dataSet, validsize, batchsize, testset);
}

void Core::setAst(APointer ast) { this->ast = ast; }

void Core::setObserver(const QHash<QString, Interpreter::ObserveFunction>& func) {
	interpreter.setObserveFunction(func);
}

void Core::compile() {
	clearAll();
	compiler.setAST(ast);
	compiler.compileAST();
	isCompile = true;
#if MODEL_DEBUG == 1
	ast->print();
	for (size_t i = 0; i < compiler.getCodes().size(); i++) {
		auto info = compiler.getCodes()[i].toString().toStdString();
		std::cout << i << " " << info << std::endl;
	}
#endif
}

void Core::clearAll() {
	compiler.clear();
	interpreter.clear();
	isCompile = false;
}

void Core::setOutputFunc(std::function<void(const QString&)> func)
{
	interpreter.setOutputFunc(func);
}

void Core::run() {
	if (!isCompile) compile();
	interpreter.setCode(compiler.getCodes());
	interpreter.run();
}
