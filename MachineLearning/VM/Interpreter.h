#pragma once

#include "MObject.h"
#include "Compiler.h"
#include "qstack.h"
#include "functional"
#include "Ref.h"

//enum class Code {
//	LOAD_INT,			// [] -> [intObject]
//	LOAD_FLOAT,			// [] -> [floatObject]
//	LOAD_STRING,		// [] -> [stringObject]
//	LOAD_BOOL,			// [] -> [boolObject]
//	LOAD_LIST,			// [obj1, obj2, obj3, 3] -> [listObject]
//	LOAD_NONE,			// [] -> [None]
//	LOAD_NAME,			// [] -> [object from environment]
//	LOAD_ATTR,			// [obj] -> [attribute_of_obj]
//	LOAD_INDEX,			// [expression, caller] -> [obj]
//	STORE_VAR,			// [obj] -> []
//	STORE_ATTR,			// [obj, caller] -> [] operand = attribute name
//	CREATE_OP,			// [stringObject] -> [operatorObject]
//	FORWARD,			// [listObject, operatorObject] -> [MatrixObj1, MatrixObj2 ...]
//	BACKWARD,			// [listObject, operatorObject] -> [MatrixObj1, MatrixObj2 ...]
//	UPDATE,				// [optimizerObject] -> []
//	INITORACCUMULATE,	// if operand is in environment, add in place, else assign. [obj] -> []
//	CREATE_LOSS,		// [strobj(lossobj)] -> [lossObj]
//	CREATE_OPTIMIZER,	// [strobj(optimizername)] -> [optimizerObj]
//	JUMP_IF_FALSE,		// [boolObj] -> [], PC = operand.toInt()
//	JUMP,				// [] -> [], PC = operand.toInt()
//	MAKE_WHILE,			// [intObj, intObj] -> [], frameStack: [] -> [frameObj(while)]
//	WHILE_END,			// frameStack: [frameObj(while)] -> []
//	UNPACK,				// [listObj(obj1, obj2)] -> [obj1, obj2]
//	TOUNDEFINE,			// [] -> [] undefine in envir
//	OBSERVE,			// [str(id)] -> [] operand is string list, from observe astnode, as statement not expression
//	// binary op		// [left, right] -> [result]
//	ADD,				// [obj1, obj2] -> [obj_ret]
//	NE, SUB,
//	LT, LE, DIV,
//	GT,
//	AND,
//	MUL,
//
//	HALT
//};

using OutputCallBackType = std::function<void(const QString&)>;

class Interpreter
{
public:
	using pointer = MObject::pointer;
public:
	using ObserveFunction = std::function<void(const RefTable&)>;
public:
	Interpreter();
	void setCode(const QVector<Instruction>& codes);
	void setObserveFunction(const QHash<QString, ObserveFunction>& funcs);
	void setDataSet(const QHash<QString, Tensor>& dataSet, size_t validsize, size_t batchsize, const QHash<QString, Tensor>& testset);
	void setFreeParams(const QHash<QString, ParamInitConfig>& freeParamInitConfigTable);
	void setOutputFunc(OutputCallBackType func) { printFunc = func; }
	void run();
private:
	int PC = 0;
private:
	void execute_load_int(QVariant& operand);
	void execute_load_float(QVariant& operand);
	void execute_load_string(QVariant& operand);
	void execute_load_bool(QVariant& operand);
	void execute_load_list();
	void execute_load_none();
	void execute_load_name(QVariant& operand);
	void execute_load_attr(QVariant& operand);
	void execute_load_index();
	void execute_store_var(QVariant& operand);
	void execute_store_attr(QVariant& operand);
	void execute_init_or_accumulate(QVariant& operand);
	void execute_jump(QVariant& operand, bool& isGo);
	void execute_jump_if_false(QVariant& operand, bool& isGo);
	void execute_make_while();
	void execute_while_end();
	void execute_unpack(QVariant& operand);
	void execute_to_undefine(QVariant& operand);
	void execute_observe(QVariant& operand);
	void execute_ne();
	void execute_gt();
	void execute_and();
	void execute_add();
	void execute_mul();
	void execute_le();
	void execute_div();
	void execute_sub();
	void execute_call(bool& isGO);
	void executer_pop();
	void execute_create_loss(QVariant& operand);
	void execute_create_op(QVariant& operand);
	void execute_create_optimizer(QVariant& operand);
	void execute_forward(QVariant& operand);
	void execute_update();
	void execute_backward(QVariant& operand);
	void execute_halt();
public:
	void clear();
private:
	pointer popValue();
	void pushValue(pointer obj);
	QSharedPointer<BlockFrameObject> popBlockFrame();
	void pushBlockFrame(QSharedPointer<BlockFrameObject> frame);
	QSharedPointer<Environment> currEnvir();
	QVector<Instruction>& currCodes();
	void pushCallFrame(QSharedPointer<Environment> newEnvir, QSharedPointer<CodeObject> newCodes);
	QSharedPointer<CallFrameObject> popCallFrame();
private:
	void registerAllBuiltin();
	void registerCos();
	void registerPrint();
	OutputCallBackType printFunc;
private:
	QStack<pointer> valueStack;
	QStack<QSharedPointer<CallFrameObject>> callFrameStack;
	QStack<QSharedPointer<BlockFrameObject>> blockFrameStack;
	QHash<QString, ObserveFunction> observeFunctionTable;
};

