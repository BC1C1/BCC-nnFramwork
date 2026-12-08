#include "Interpreter.h"

using pointer = MObject::pointer;

Interpreter::Interpreter() {
	pushCallFrame(makeShared<Environment>(), makeShared<CodeObject>());
	currEnvir()->assignHere("!isTrain", makeShared<BoolObject>(true));
	registerAllBuiltin();
	printFunc = [](const QString& info) {std::cout << info.toStdString(); };
}

void Interpreter::setCode(const QVector<Instruction>& codes)
{
	currCodes() = codes;
}

void Interpreter::setObserveFunction(const QHash<QString, ObserveFunction>& funcs) {
	observeFunctionTable = funcs;
}

void Interpreter::setDataSet(const QHash<QString, Tensor>& dataSet, size_t validsize, size_t batchsize, const QHash<QString, Tensor>& testset) {
	QHash<pointer, pointer> data;
	for (auto iter = dataSet.begin(); iter != dataSet.end(); ++iter) {
		auto stringobj = makeShared<StringObject>(iter.key());
		auto matrixobj = makeShared<TensorObject>(iter.value());
		data[stringobj] = matrixobj;
	} // 这里做，保持DictObject本身运行时对象的性质
	auto dataobj = makeShared<DictObject>(std::move(data));
	auto datasetobj = makeShared<DatasetObject>(validsize, batchsize, dataobj);
	currEnvir()->assignHere("!dataset", datasetobj);
	QHash<pointer, pointer> data1;
	for (auto iter = testset.begin(); iter != testset.end(); ++iter) {
		auto stringobj = makeShared<StringObject>(iter.key());
		auto matrixobj = makeShared<TensorObject>(iter.value());
		data1[stringobj] = matrixobj;
	}
	auto dataobj1 = makeShared<DictObject>(std::move(data1));
	auto datasetobj1 = makeShared<DatasetObject>(validsize, batchsize, dataobj1);
	datasetobj1->asTest();
	currEnvir()->assignHere("!testdataset", datasetobj1);
}

void Interpreter::setFreeParams(const QHash<QString, ParamInitConfig>& freeParamInitConfigTable)
{
	auto set = freeParamInitConfigTable.keys();
	std::sort(set.begin(), set.end());
	for (const auto& name : set) {
		auto tensorObj = makeShared<TensorObject>(Tensor());
		currEnvir()->assignHere(name, tensorObj);
	}
}

void Interpreter::run() {
	while (true) {
		bool isGo = true;
		auto currCodeType = currCodes()[PC].code;
		auto& operand = currCodes()[PC].operand;
		switch (currCodeType)
		{
		case Code::LOAD_INT:			execute_load_int(operand);				break;
		case Code::LOAD_FLOAT:			execute_load_float(operand);			break;
		case Code::LOAD_STRING:			execute_load_string(operand);			break;
		case Code::LOAD_BOOL:			execute_load_bool(operand);				break;
		case Code::LOAD_LIST:			execute_load_list();					break;
		case Code::LOAD_NONE:			execute_load_none();					break;
		case Code::LOAD_NAME:			execute_load_name(operand);				break;
		case Code::LOAD_ATTR:			execute_load_attr(operand);				break;
		case Code::LOAD_INDEX:			execute_load_index();					break;
		case Code::STORE_VAR:			execute_store_var(operand);				break;
		case Code::STORE_ATTR:			execute_store_attr(operand);			break;
		case Code::CREATE_OP:			execute_create_op(operand);				break;
		case Code::CREATE_LOSS:			execute_create_loss(operand);			break;
		case Code::CREATE_OPTIMIZER:	execute_create_optimizer(operand);		break;
		case Code::FORWARD:				execute_forward(operand);				break;
		case Code::BACKWARD:			execute_backward(operand);				break;
		case Code::UPDATE:				execute_update();						break;
		case Code::INITORACCUMULATE:	execute_init_or_accumulate(operand);	break;
		case Code::JUMP:				execute_jump(operand, isGo);			break;
		case Code::JUMP_IF_FALSE:		execute_jump_if_false(operand, isGo);	break;
		case Code::MAKE_WHILE:			execute_make_while();					break;
		case Code::WHILE_END:			execute_while_end();					break;
		case Code::UNPACK:				execute_unpack(operand);				break;
		case Code::TOUNDEFINE:			execute_to_undefine(operand);			break;
		case Code::OBSERVE:				execute_observe(operand);				break;
		case Code::NE:					execute_ne();							break;
		case Code::GT:					execute_gt();							break;
		case Code::AND:					execute_and();							break;
		case Code::ADD:					execute_add();							break;
		case Code::MUL:					execute_mul();							break;
		case Code::LE:					execute_le();							break;
		case Code::DIV:					execute_div();							break;
		case Code::SUB:					execute_sub();							break;
		case Code::CALL:				execute_call(isGo);						break;
		case Code::POP:					executer_pop();							break;
		case Code::HALT:				execute_halt();							return;
		default:
			throw std::runtime_error("UNKNOWN CODE WHILE RUNNING");
		}
		if (isGo)
			PC++;
	}
}

void Interpreter::execute_load_int(QVariant& operand) {
	int value = operand.toInt();
	auto obj = makeShared<IntObject>(value);
	pushValue(obj);
}

void Interpreter::execute_load_float(QVariant& operand) {
	double value = operand.toDouble();
	auto obj = makeShared<FloatObject>(value);
	pushValue(obj);
}

void Interpreter::execute_load_string(QVariant& operand) {
	QString value = operand.toString();
	auto obj = makeShared<StringObject>(value);
	pushValue(obj);
}

void Interpreter::execute_load_bool(QVariant& operand)
{
	bool value = operand.toBool();
	auto obj = makeShared<BoolObject>(value);
	pushValue(obj);
}

void Interpreter::execute_load_list() {
	auto intObj = popValue();
	assert(intObj->getType() == MType::Int);
	auto value = intObj->getValue().toInt();
	QVector<pointer> listContainer(value);
	for (int i = listContainer.size() - 1; i >= 0; i--) {
		listContainer[i] = popValue();
	}
	auto obj = makeShared<ListObject>(std::move(listContainer));
	pushValue(obj);
}

void Interpreter::execute_load_none() {
	pushValue(makeShared<NoneObject>());
}

void Interpreter::execute_load_name(QVariant& operand) {
	QString name = operand.toString();
	auto obj = currEnvir()->getObject(name);
	pushValue(obj);
}

void Interpreter::execute_load_attr(QVariant& operand) {
	QString name = operand.toString();
	auto obj = popValue()->__getattribute__(name);
	pushValue(obj);
}

void Interpreter::execute_load_index() {
	auto caller = popValue();
	auto expression = popValue();
	auto obj = caller->__getitem__(expression);
	pushValue(obj);
}

void Interpreter::execute_store_var(QVariant& operand) {
	QString name = operand.toString();
	auto obj = popValue();
	currEnvir()->assignHere(name, obj);
}

void Interpreter::execute_store_attr(QVariant& operand)
{
	auto caller = popValue();
	auto attrname = operand.toString();
	auto obj = popValue();
	caller->__setattribute__(attrname, obj);
}

void Interpreter::execute_init_or_accumulate(QVariant& operand) {
	QString name = operand.toString();
	auto ret = currEnvir()->find(name);
	if (ret) {
		auto obj = currEnvir()->getObject(name);
		obj->__iadd__(popValue());
	}
	else {
		currEnvir()->assignHere(name, valueStack.pop());
	}
}

void Interpreter::execute_jump(QVariant& operand, bool& isGo) {
	PC = operand.toInt();
	isGo = false;
}

void Interpreter::execute_jump_if_false(QVariant& operand, bool& isGo) {
	auto isJump = !popValue()->getValue().toBool(); // 如果是假那么跳转，所以有!
	if (isJump) {
		isGo = false;
		PC = operand.toInt();
	}
	// 如果不跳转就啥也不做
}

void Interpreter::execute_make_while() {
	auto endPC = popValue()->getValue().toInt();
	auto beginPC = popValue()->getValue().toInt();
	auto whileFrame = makeShared<BlockFrameObject>(BlockFrameObject::FrameType::WHILE);
	whileFrame->setBeginAndEndPC(beginPC, endPC);
	pushBlockFrame(whileFrame);
}

void Interpreter::execute_while_end() {
	auto frame = popBlockFrame();
	assert(frame->getFrameType() == BlockFrameObject::FrameType::WHILE);
}

void Interpreter::execute_unpack(QVariant& operand) {
	auto value = popValue();
	if (value->getType() != MType::List)
		throw std::runtime_error("This is a non-expandable object"); // 程序能死在这里就好
	auto obj = (ListObject*)(value.get());
	if (operand.toInt() != obj->getData().size())
		throw std::runtime_error("Mismatch in the number of items expanded");
	for (const auto& o : obj->getData()) {
		pushValue(o);
	}
}

void Interpreter::execute_to_undefine(QVariant& operand) {
	currEnvir()->deleteVar(operand.toString());
}

void Interpreter::execute_observe(QVariant& operand) {
	auto id = popValue()->getValue().toString();
	auto container = operand.toStringList();
	if (container.isEmpty()) return;
	auto iter = observeFunctionTable.find(id);
	if (iter == observeFunctionTable.end())
		throw std::runtime_error("no observe function");
	RefTable ret;
	for (const auto& name : operand.toStringList()) {
		ret.insert(name, { name, currEnvir() });
	}
	iter.value()(ret);
}

void Interpreter::execute_ne() {
	auto right = popValue();
	auto left = popValue();
	auto result = left->__ne__(right);
	pushValue(result);
}

void Interpreter::execute_gt()
{
	auto right = popValue();
	auto left = popValue();
	auto result = left->__gt__(right);
	pushValue(result);
}

void Interpreter::execute_and() {
	auto right = popValue();
	auto left = popValue();
	auto result = left->__and__(right);
	pushValue(result);
}

void Interpreter::execute_add() {
	auto right = popValue();
	auto left = popValue();
	auto result = left->__add__(right);
	pushValue(result);
}

void Interpreter::execute_mul()
{
	auto right = popValue();
	auto left = popValue();
	auto result = left->__mul__(right);
	pushValue(result);
}

void Interpreter::execute_le()
{
	auto right = popValue();
	auto left = popValue();
	auto result = left->__le__(right);
	pushValue(result);
}

void Interpreter::execute_div()
{
	auto right = popValue();
	auto left = popValue();
	auto result = left->__div__(right);
	pushValue(result);
}

void Interpreter::execute_sub()
{
	auto right = popValue();
	auto left = popValue();
	auto result = left->__sub__(right);
	pushValue(result);
}

void Interpreter::execute_call(bool& isGO)
{
	auto params = popValue();
	auto caller = popValue();
	auto callerscaller = popValue();
	auto callerType = caller->getType();
	if (callerType == MType::Function) {
		auto callerobj = (FunctionObject*)(caller.get());
		if (callerobj->isBuiltin == false)
			throw std::runtime_error("not implemented");
		auto newEnvir = makeShared<Environment>(currEnvir());
		caller->__call__(params, newEnvir);
		auto& cfunc = callerobj->cfunc;
		pushValue(cfunc(callerscaller, params, newEnvir));
		return;
	}
	else {
		throw std::runtime_error("not a callable");
	}
}

void Interpreter::executer_pop()
{
	popValue();
}

void Interpreter::execute_create_loss(QVariant& operand) {
	auto config = operand.toHash();
	auto outputName = config["outputName"].toString();
	auto lossNameObj = popValue();
	auto lname = lossNameObj->getValue().toString();
	auto obj = makeShared<LossFunctionObject>(lname, outputName, config);
	pushValue(obj);
}

void Interpreter::execute_create_op(QVariant& operand) {
	auto configData = operand.value<QVariantHash>();
	auto stringObj = popValue();
	assert(stringObj->getType() == MType::String);
	auto operatorName = stringObj->getValue().toString();
	auto obj = makeShared<OperatorObject>(operatorName, std::move(configData));
	pushValue(obj);
}

void Interpreter::execute_create_optimizer(QVariant& operand) {
	auto optimizerName = popValue();
	QVariantHash config = operand.toHash();
	auto obj = makeShared<OptimizerObject>(optimizerName->getValue().toString(), config);
	QStringList namelist = config["operators"].toStringList();
	for (const auto& name : namelist) {
		auto op = currEnvir()->getObject(name);
		obj->addLayer(op);
	}
	pushValue(obj);
}

void Interpreter::execute_forward(QVariant& operand) {
	auto opObj = popValue();
	auto paramlist = popValue();
	assert(paramlist->getType() == MType::List);
	auto obj = (ListObject*)(paramlist.get());
	auto isTrain = currEnvir()->getObject("!isTrain");
	obj->getData().append(isTrain);
	auto result = opObj->__forward__(paramlist);
	pushValue(result);
}

void Interpreter::execute_update() {
	auto optimzerObj = popValue();
	optimzerObj->__update__();
}

void Interpreter::execute_backward(QVariant& operand) {
	auto opObj = popValue();
	auto paramlist = popValue();
	auto result = opObj->__backward__(paramlist);
	pushValue(result);
}

void Interpreter::execute_halt() {
	PC = 0;
}

// clear 是为了恢复到初始状态
void Interpreter::clear() {
	PC = 0;
	// 原来是code.clear，但是下一次调用的时候会setCode，于是会被覆盖成新的code
	valueStack.clear();
	blockFrameStack.clear();
}

pointer Interpreter::popValue() { return valueStack.pop(); }

void Interpreter::pushValue(pointer obj) { valueStack.push(obj); }

QSharedPointer<BlockFrameObject> Interpreter::popBlockFrame() { return blockFrameStack.pop(); }

void Interpreter::pushBlockFrame(QSharedPointer<BlockFrameObject> frame) { blockFrameStack.push(frame); }

QSharedPointer<Environment> Interpreter::currEnvir()
{
	return callFrameStack.top()->environment;
}

QVector<Instruction>& Interpreter::currCodes()
{
	return **(callFrameStack.top()->codes);
}

void Interpreter::pushCallFrame(QSharedPointer<Environment> newEnvir, QSharedPointer<CodeObject> newCodes)
{
	callFrameStack.push(makeShared<CallFrameObject>(newEnvir, newCodes));
}

QSharedPointer<CallFrameObject> Interpreter::popCallFrame()
{
	return callFrameStack.pop();
}

void Interpreter::registerAllBuiltin()
{
	registerCos();
	registerPrint();
}

void Interpreter::registerCos()
{
	auto param = makeShared<ListObject>(QVector<pointer>{ makeShared<StringObject>("!x") });
	auto func = makeShared<FunctionObject>("cos", param, nullptr, true, nullptr);
	currEnvir()->assignHere("cos", func);
	auto ptr = [](const pointer& self, const pointer& params, const pointer& environment) -> pointer {
		assert(environment->getType() == MType::Environment);
		auto env = (Environment*)(environment.get());
		auto value = env->getObject("!x")->asDouble();
		return makeShared<FloatObject>(cos(value));
		};
	func->cfunc = ptr;
}

void Interpreter::registerPrint()
{
	auto param = makeShared<ListObject>(QVector<pointer>{makeShared<StringObject>("!e")});
	auto func = makeShared<FunctionObject>("print", param, nullptr, true, nullptr, true);
	currEnvir()->assignHere("print", func);
	auto ptr = [=](const pointer& self, const pointer& params, const pointer& environment) -> pointer {
		assert(environment->getType() == MType::Environment);
		auto env = (Environment*)(environment.get());
		auto list = env->getObject("!e");
		auto listobj = (ListObject*)(list.get());
		QString info = "";
		for (const auto& s : listobj->getData()) {
			auto str = s->__str__();
			//printFunc(str->asString());
			info.append(str->asString());
		}
		printFunc(info);
		return makeShared<NoneObject>();
		};
	func->cfunc = ptr;
}
