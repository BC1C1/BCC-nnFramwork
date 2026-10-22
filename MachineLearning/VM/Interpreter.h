#pragma once

#include "MObject.h"
#include "Compiler.h"
#include "qstack.h"

//enum class Code {
//	LOAD_INT,		// [] -> [intObject]
//	LOAD_STRING,	// [] -> [stringObject]
//	LOAD_LIST,		// [obj1, obj2, obj3, 3] -> [listObject]
//	LOAD_NAME,		// [] -> [object from environment]
//	STORE_VAR,		// [obj] -> []
//	CREATE_OP,		// [stringObject] -> [operatorObject]
//	FORWARD,		// [listObject, operatorObject] -> [listObject]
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
			auto& operand = codes[PC].oprand;
			switch (currCodeType)
			{
			case Code::LOAD_INT:	execute_load_int(operand);		break;
			case Code::LOAD_STRING:	execute_load_string(operand);	break;
			case Code::LOAD_LIST:	execute_load_list();			break;
			case Code::LOAD_NAME:	execute_load_name(operand);		break;
			case Code::STORE_VAR:	execute_store_var(operand);		break;
			case Code::CREATE_OP:	execute_create_op(operand);		break;
			case Code::FORWARD:		execute_forward(operand);		break;
			case Code::HALT:		return;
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
		auto value = ((IntObject*)(intObj.get()))->getValue();
		QVector<pointer> listContainer;
		listContainer.reserve(value);
		for (int i = listContainer.size() - 1; i >= 0; i++) {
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
	void execute_create_op(QVariant& operand) {
		auto configData = operand.value<StringIntHash>();
		auto stringObj = valueStack.pop();
		assert(stringObj->getType() == MType::String);
		QString operatorName = ((StringObject*)(stringObj.get()))->getValue();
		auto obj = makeShared<OperatorObject>(operatorName, std::move(configData));
		valueStack.push(obj);
	}
	void execute_forward(QVariant& operand) {
		auto operatorObj = valueStack.pop();
		auto paramlist = valueStack.pop();
		auto opObj = (OperatorObject*)(operatorObj.get());
		auto result = opObj->forward(paramlist);
		valueStack.push(result);
	}
private:
	QVector<Instruction> codes;
	QStack<pointer> valueStack;
	QSharedPointer<Environment> envir;
};