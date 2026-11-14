#include "Instruction.h"

QString CodeToQString(Code code)
{
	switch (code)
	{
	case Code::LOAD_INT:		return QStringLiteral("LOAD_INT");
	case Code::LOAD_FLOAT:		return QStringLiteral("LOAD_FLOAT");
	case Code::LOAD_STRING:		return QStringLiteral("LOAD_STRING");
	case Code::LOAD_BOOL:		return QStringLiteral("LOAD_BOOL");
	case Code::LOAD_LIST:		return QStringLiteral("LOAD_LIST");
	case Code::LOAD_NONE:		return QStringLiteral("LOAD_NONE");
	case Code::LOAD_NAME:		return QStringLiteral("LOAD_NAME");
	case Code::LOAD_INDEX:		return QStringLiteral("LOAD_INDEX");
	case Code::STORE_VAR:		return QStringLiteral("STORE_VAR");
	case Code::STORE_ATTR:		return QStringLiteral("STORE_ATTR");
	case Code::CREATE_OP:		return QStringLiteral("CREATE_OP");
	case Code::FORWARD:			return QStringLiteral("FORWARD");
	case Code::UPDATE:			return QStringLiteral("UPDATE");
	case Code::HALT:			return QStringLiteral("HALT");
	case Code::ADD:				return QStringLiteral("ADD");
	case Code::INITORACCUMULATE:return QStringLiteral("INITORACCUMULATE");
	case Code::BACKWARD:		return QStringLiteral("BACKWARD");
	case Code::CREATE_LOSS:		return QStringLiteral("CREATE_LOSS");
	case Code::JUMP:			return QStringLiteral("JUMP");
	case Code::JUMP_IF_FALSE:	return QStringLiteral("JUMP_IF_FALSE");
	case Code::MAKE_WHILE:		return QStringLiteral("MAKE_WHILE");
	case Code::WHILE_END:		return QStringLiteral("WHILE_END");
	case Code::UNPACK:			return QStringLiteral("UNPACK");
	case Code::TOUNDEFINE:		return QStringLiteral("TOUNDEFINE");
	case Code::NE:				return QStringLiteral("NE");
	case Code::LT:				return QStringLiteral("LT");
	case Code::GT:				return QStringLiteral("GT");
	case Code::AND:				return QStringLiteral("AND");
	case Code::LOAD_ATTR:		return QStringLiteral("LOAD_ATTR");
	case Code::OBSERVE:			return QStringLiteral("OBSERVE");
	case Code::CREATE_OPTIMIZER:return QStringLiteral("CREATE_OPTIMIZER");
	case Code::MUL:				return QStringLiteral("MUL");
	case Code::SUB:				return QStringLiteral("SUB");
	case Code::DIV:				return QStringLiteral("DIV");
	case Code::POP:				return QStringLiteral("POP");
	case Code::LE:				return QStringLiteral("LE");
	case Code::CALL:			return QStringLiteral("CALL");
	}
	return QStringLiteral("UNKNOWN");
}
