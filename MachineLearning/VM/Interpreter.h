#pragma once

#include "MObject.h"
#include "Compiler.h"
#include "qstack.h"
#include "functional"

//enum class Code {
//	LOAD_INT,			// [] -> [intObject]
//	LOAD_STRING,		// [] -> [stringObject]
//	LOAD_LIST,			// [obj1, obj2, obj3, 3] -> [listObject]
//	LOAD_NONE,			// [] -> [None]
//	LOAD_NAME,			// [] -> [object from environment]
//	LOAD_ATTR,			// [obj] -> [attribute_of_obj]
//	LOAD_INDEX,			// [expression, caller] -> [obj]
//	STORE_VAR,			// [obj] -> []
//	CREATE_OP,			// [stringObject] -> [operatorObject]
//	FORWARD,			// [listObject, operatorObject] -> [MatrixObj1, MatrixObj2 ...]
//	BACKWARD,			// [listObject, operatorObject] -> [MatrixObj1, MatrixObj2 ...]
//	UPDATE,				// [optimizerObject] -> []
//	ADD,				// [obj1, obj2] -> [obj_ret]
//	INITORACCUMULATE,	// if operand is in environment, add in place, else assign. [obj] -> []
//	CREATE_LOSS,		// [strobj(outputname), strobj(lossobj)] -> [lossObj]
//	CREATE_OPTIMIZER,	// [strobj(optimizername)] -> [optimizerObj]
//	JUMP_IF_FALSE,		// [boolObj] -> [], PC = operand.toInt()
//	JUMP,				// [] -> [], PC = operand.toInt()
//	MAKE_WHILE,			// [intObj, intObj] -> [], frameStack: [] -> [frameObj(while)]
//	WHILE_END,			// frameStack: [frameObj(while)] -> []
//	UNPACK,				// [listObj(obj1, obj2)] -> [obj1, obj2]
//	TOUNDEFINE,			// [] -> [] undefine in envir
//	OBSERVE,			// [] -> [] operand is string list, from observe astnode, as statement not expression
//	// binary op		// [left, right] -> [result]
//	NE,
//	AND,
//
//	HALT
//};

class Interpreter
{
public:
	using pointer = MObject::pointer;
public:
	using ObserveFunction = std::function<void(const QHash<QString, pointer>&)>;
public:
	Interpreter() {
		envir = makeShared<Environment>();
	}
	void setCode(const QVector<Instruction>& codes) {
		this->codes = codes;
	}
	void setObserveFunction(const QHash<QString, ObserveFunction>& funcs) {
		observeFunctionTable = funcs;
	}
	void setDataSet(const QHash<QString, Matrix>& dataSet, size_t validsize, size_t batchsize) {
		QHash<pointer, pointer> data;
		for (auto iter = dataSet.begin(); iter != dataSet.end(); ++iter) {
			auto stringobj = makeShared<StringObject>(iter.key());
			auto matrixobj = makeShared<MatrixObject>(iter.value());
			data[stringobj] = matrixobj;
		} // 这里做，保持DictObject本身运行时对象的性质
		auto dataobj = makeShared<DictObject>(std::move(data));
		auto datasetobj = makeShared<DatasetObject>(validsize, batchsize, dataobj);
		envir->assignHere("!dataset", datasetobj);
	}
	void run() {
		while (true) {
			bool isGo = true;
			auto currCodeType = codes[PC].code;
			auto& operand = codes[PC].operand;
			switch (currCodeType)
			{
			case Code::LOAD_INT:			execute_load_int(operand);				break;
			case Code::LOAD_FLOAT:			execute_load_float(operand);			break;
			case Code::LOAD_STRING:			execute_load_string(operand);			break;
			case Code::LOAD_LIST:			execute_load_list();					break;
			case Code::LOAD_NONE:			execute_load_none();					break;
			case Code::LOAD_NAME:			execute_load_name(operand);				break;
			case Code::LOAD_ATTR:			execute_load_attr(operand);				break;
			case Code::LOAD_INDEX:			execute_load_index();					break;
			case Code::STORE_VAR:			execute_store_var(operand);				break;
			case Code::CREATE_OP:			execute_create_op(operand);				break;
			case Code::CREATE_LOSS:			execute_create_loss();					break;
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
			case Code::AND:					execute_and();							break;
			case Code::ADD:					execute_add();							break;
			case Code::HALT:				execute_halt();							return;
			default:
				throw;
			}
			if (isGo)
				PC++;
		}
	}
private:
	int PC = 0;

private:
	void execute_load_int(QVariant& operand) {
		int value = operand.toInt();
		auto obj = makeShared<IntObject>(value);
		pushValue(obj);
	}
	void execute_load_float(QVariant& operand) {
		double value = operand.toDouble();
		auto obj = makeShared<FloatObject>(value);
		pushValue(obj);
	}
	void execute_load_string(QVariant& operand) {
		QString value = operand.toString();
		auto obj = makeShared<StringObject>(value);
		pushValue(obj);
	}
	void execute_load_list() {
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
	void execute_load_none() {
		pushValue(makeShared<NoneObject>());
	}
	void execute_load_name(QVariant& operand) {
		QString name = operand.toString();
		auto obj = envir->getObject(name);
		pushValue(obj);
	}
	void execute_load_attr(QVariant& operand) {
		QString name = operand.toString();
		auto obj = popValue()->__getattribute__(name);
		pushValue(obj);
	}
	void execute_load_index() {
		auto caller = popValue();
		auto expression = popValue();
		auto obj = caller->__getitem__(expression);
		pushValue(obj);
	}
	void execute_store_var(QVariant& operand) {
		QString name = operand.toString();
		auto obj = popValue();
		envir->assignHere(name, obj);
	}
	void execute_init_or_accumulate(QVariant& operand) {
		QString name = operand.toString();
		auto ret = envir->find(name);
		if (ret) {
			auto obj = envir->getObject(name);
			obj->__iadd__(popValue());
		}
		else {
			envir->assignHere(name, valueStack.pop());
		}
	}
	void execute_jump(QVariant& operand, bool& isGo) {
		PC = operand.toInt();
		isGo = false;
	}
	void execute_jump_if_false(QVariant& operand, bool& isGo) {
		auto isJump = !popValue()->getValue().toBool(); // 如果是假那么跳转，所以有!
		if (isJump) {
			isGo = false;
			PC = operand.toInt();
		}
		// 如果不跳转就啥也不做
	}
	void execute_make_while() {
		auto endPC = popValue()->getValue().toInt();
		auto beginPC = popValue()->getValue().toInt();
		auto whileFrame = makeShared<FrameObject>(FrameObject::FrameType::WHILE);
		whileFrame->setBeginAndEndPC(beginPC, endPC);
		pushFrame(whileFrame);
	}
	void execute_while_end() {
		auto frame = popFrame();
		assert(frame->getFrameType() == FrameObject::FrameType::WHILE);
	}
	void execute_unpack(QVariant& operand) {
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
	void execute_to_undefine(QVariant& operand) {
		envir->deleteVar(operand.toString());
	}
	void execute_observe(QVariant& operand) {
		auto id = popValue()->getValue().toString();
		auto container = operand.toStringList();
		if (container.isEmpty()) return;
		auto iter = observeFunctionTable.find(id);
		if (iter == observeFunctionTable.end())
			throw std::runtime_error("no observe function");
		QHash<QString, pointer> ret;
		for (const auto& name : operand.toStringList()) {
			auto obj = envir->getObject(name);
			ret[name] = obj;
		}
		iter.value()(ret);
	}
	void execute_ne() {
		auto right = popValue();
		auto left = popValue();
		auto result = left->__ne__(right);
		pushValue(result);
	}
	void execute_and() {
		auto right = popValue();
		auto left = popValue();
		auto result = left->__and__(right);
		pushValue(result);
	}
	void execute_add() {
		auto right = popValue();
		auto left = popValue();
		auto result = left->__add__(right);
		pushValue(result);
	}
	void execute_create_loss() {
		auto lossNameObj = popValue();
		auto outputnameObj = popValue();
		auto lname = lossNameObj->getValue().toString();
		auto oname = outputnameObj->getValue().toString();
		auto obj = makeShared<LossFunctionObject>(lname, oname);
		pushValue(obj);
	}
	void execute_create_op(QVariant& operand) {
		auto configData = operand.value<StringIntHash>();
		auto stringObj = popValue();
		assert(stringObj->getType() == MType::String);
		auto operatorName = stringObj->getValue().toString();
		auto obj = makeShared<OperatorObject>(operatorName, std::move(configData));
		pushValue(obj);
	}
	void execute_create_optimizer(QVariant& operand) {
		auto optimizerName = popValue();
		auto obj = makeShared<OptimizerObject>(optimizerName->getValue().toString());
		for (const auto& name : operand.toStringList()) {
			auto op = envir->getObject(name);
			obj->addLayer(op);
		}
		pushValue(obj);
	}
	void execute_forward(QVariant& operand) {
		auto opObj = popValue();
		auto paramlist = popValue();
		auto result = opObj->__forward__(paramlist);
		assert(result->getType() == MType::List);
		auto& elements = ((ListObject*)(result.get()))->getData();
		for (auto ele : elements) {
			pushValue(ele);
		}
	}
	void execute_update() {
		auto optimzerObj = popValue();
		optimzerObj->__update__();
	}
	void execute_backward(QVariant& operand) {
		auto opObj = popValue();
		auto paramlist = popValue();
		auto result = opObj->__backward__(paramlist);
		assert(result->getType() == MType::List);
		auto& elements = ((ListObject*)(result.get()))->getData();
		for (auto ele : elements) {
			pushValue(ele);
		}
	}
	void execute_halt() {
		PC = 0;
	}
public:
	void clear() {
		PC = 0;
		codes.clear();
		valueStack.clear();
		frameStack.clear();
	}
private:
	pointer popValue() { return valueStack.pop(); }
	void pushValue(pointer obj) { valueStack.push(obj); }
	QSharedPointer<FrameObject> popFrame() { return frameStack.pop(); }
	void pushFrame(QSharedPointer<FrameObject> frame) { frameStack.push(frame); }
private:
	QVector<Instruction> codes;
	QStack<pointer> valueStack;
	QSharedPointer<Environment> envir;
	QStack<QSharedPointer<FrameObject>> frameStack;
	QHash<QString, ObserveFunction> observeFunctionTable;
};