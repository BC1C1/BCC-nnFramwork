#pragma once

#include "qstring.h"
#include "qvariant.h"

enum class Code {
	LOAD_INT,			// [] -> [intObject]
	LOAD_FLOAT,			// [] -> [floatObject]
	LOAD_STRING,		// [] -> [stringObject]
	LOAD_BOOL,			// [] -> [boolObject]
	LOAD_LIST,			// [obj1, obj2, obj3, 3] -> [listObject]
	LOAD_NONE,			// [] -> [None]
	LOAD_NAME,			// [] -> [object from environment]
	LOAD_ATTR,			// [obj] -> [attribute_of_obj]
	LOAD_INDEX,			// [expression, caller] -> [obj]
	STORE_VAR,			// [obj] -> []
	STORE_ATTR,			// [obj, caller] -> [] operand = attribute name
	CREATE_OP,			// [stringObject] -> [operatorObject]
	FORWARD,			// [listObject, operatorObject] -> [MatrixObj1, MatrixObj2 ...]
	BACKWARD,			// [listObject, operatorObject] -> [MatrixObj1, MatrixObj2 ...]
	UPDATE,				// [optimizerObject] -> []
	INITORACCUMULATE,	// if operand is in environment, add in place, else assign. [obj] -> []
	CREATE_LOSS,		// [strobj(outputname), strobj(lossobj)] -> [lossObj]
	CREATE_OPTIMIZER,	// [strobj(optimizername)] -> [optimizerObj]
	JUMP_IF_FALSE,		// [boolObj] -> [], PC = operand.toInt()
	JUMP,				// [] -> [], PC = operand.toInt()
	MAKE_WHILE,			// [intObj, intObj] -> [], frameStack: [] -> [frameObj(while)]
	WHILE_END,			// frameStack: [frameObj(while)] -> []
	UNPACK,				// [listObj(obj1, obj2)] -> [obj1, obj2]
	TOUNDEFINE,			// [] -> [] undefine in envir
	OBSERVE,			// [str(id)] -> [] operand is string list, from observe astnode, as statement not expression
	// binary op		// [left, right] -> [result]
	ADD,				// [obj1, obj2] -> [obj_ret]
	NE, SUB,
	LT, LE, DIV,
	GT,
	AND,
	MUL,

	CALL,				// [caller, params] -> [return object]
	POP,				// [object] -> []
	HALT
};

QString CodeToQString(Code code);

struct Instruction {
	Instruction(Code code, QVariant operand = QVariant()) : code(code), operand(operand) {}
	Code code;
	QVariant operand;

	QString toString() const {
		QString codeStr = CodeToQString(this->code) + " ";
		if (this->operand.isValid() && !this->operand.isNull()) {
			return QString("%1 %2 ").arg(codeStr).arg(this->operand.toString());
		}
		return codeStr;
	}
};