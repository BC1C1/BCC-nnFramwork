#pragma once

#include "MObject.h"
#include "Compiler.h"
#include "qstack.h"

//enum class Code {
//	LOAD_INT,			// [] -> [intObject]
//	LOAD_STRING,		// [] -> [stringObject]
//	LOAD_LIST,			// [obj1, obj2, obj3, 3] -> [listObject]
//	LOAD_NAME,			// [] -> [object from environment]
//	STORE_VAR,			// [obj] -> []
//	CREATE_OP,			// [stringObject] -> [operatorObject]
//	FORWARD,			// [listObject, operatorObject] -> [MatrixObj1, MatrixObj2 ...]
//	BACKWARD,			// [listObject, operatorObject] -> [MatrixObj1, MatrixObj2 ...]
//	ADD,				// [obj1, obj2] -> [obj_ret]
//	INITORACCUMULATE,	// if operand is in environment, add in place, else assign. [obj] -> []
//	CREATE_LOSS,		// [strobj(outputname), strobj(lossobj)] -> []
//	HALT
//};

class Interpreter
{
public:
	using pointer = MObject::pointer;
public:
	Interpreter() {
		envir = makeShared<Environment>();
	}
	void setCode(const QVector<Instruction>& codes) {
		this->codes = codes;
	}
	void run() {
		while (true) {
			auto currCodeType = codes[PC].code;
			auto& operand = codes[PC].operand;
			switch (currCodeType)
			{
			case Code::LOAD_INT:			execute_load_int(operand);				break;
			case Code::LOAD_STRING:			execute_load_string(operand);			break;
			case Code::LOAD_LIST:			execute_load_list();					break;
			case Code::LOAD_NAME:			execute_load_name(operand);				break;
			case Code::STORE_VAR:			execute_store_var(operand);				break;
			case Code::CREATE_OP:			execute_create_op(operand);				break;
			case Code::CREATE_LOSS:			execute_create_loss();					break;
			case Code::FORWARD:				execute_forward(operand);				break;
			case Code::BACKWARD:			execute_backward(operand);				break;
			case Code::INITORACCUMULATE:	execute_init_or_accumulate(operand);	break;
			case Code::HALT:				execute_halt();							return;
			default:
				throw;
			}
			PC++;
		}
	}
private:
	int PC = 0;

private:
	void execute_load_int(QVariant& operand) {
		int value = operand.toInt();
		auto obj = makeShared<IntObject>(value);
		valueStack.push(obj);
	}
	void execute_load_string(QVariant& operand) {
		QString value = operand.toString();
		auto obj = makeShared<StringObject>(value);
		valueStack.push(obj);
	}
	void execute_load_list() {
		auto intObj = valueStack.pop();
		assert(intObj->getType() == MType::Int);
		auto value = intObj->getValue().toInt();
		QVector<pointer> listContainer(value);
		for (int i = listContainer.size() - 1; i >= 0; i--) {
			listContainer[i] = valueStack.pop();
		}
		auto obj = makeShared<ListObject>(std::move(listContainer));
		valueStack.push(obj);
	}
	void execute_load_name(QVariant& operand) {
		QString name = operand.toString();
		auto obj = envir->getObject(name);
		valueStack.push(obj);
	}
	void execute_store_var(QVariant& operand) {
		QString name = operand.toString();
		auto obj = valueStack.pop();
		envir->assignHere(name, obj);
	}
	void execute_init_or_accumulate(QVariant& operand) {
		QString name = operand.toString();
		auto ret = envir->find(name);
		if (ret) {
			auto obj = envir->getObject(name);
			obj->__iadd__(valueStack.pop());
		}
		else {
			envir->assignHere(name, valueStack.pop());
		}
	}
	void execute_create_loss() {
		auto lossNameObj = valueStack.pop();
		auto outputnameObj = valueStack.pop();
		auto lname = lossNameObj->getValue().toString();
		auto oname = outputnameObj->getValue().toString();
		auto obj = makeShared<LossFunctionObject>(lname, oname);
		valueStack.push(obj);
	}
	void execute_create_op(QVariant& operand) {
		auto configData = operand.value<StringIntHash>();
		auto stringObj = valueStack.pop();
		assert(stringObj->getType() == MType::String);
		auto operatorName = stringObj->getValue().toString();
		auto obj = makeShared<OperatorObject>(operatorName, std::move(configData));
		valueStack.push(obj);
	}
	void execute_forward(QVariant& operand) {
		auto opObj = valueStack.pop();
		auto paramlist = valueStack.pop();
		auto result = opObj->__forward__(paramlist);
		assert(result->getType() == MType::List);
		auto& elements = ((ListObject*)(result.get()))->getData();
		for (auto ele : elements) {
			valueStack.push(ele);
		}
	}
	void execute_backward(QVariant& operand) {
		auto opObj = valueStack.pop();
		auto paramlist = valueStack.pop();
		auto result = opObj->__backward__(paramlist);
		assert(result->getType() == MType::List);
		auto& elements = ((ListObject*)(result.get()))->getData();
		for (auto ele : elements) {
			valueStack.push(ele);
		}
	}
	void execute_halt() {
		PC = 0;
	}
private:
	QVector<Instruction> codes;
	QStack<pointer> valueStack;
	QSharedPointer<Environment> envir;
};