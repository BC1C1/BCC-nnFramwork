#include "Compiler.h"

QString CodeToQString(Code code)
{
	switch (code)
	{
	case Code::LOAD_INT:		return QStringLiteral("LOAD_INT");
	case Code::LOAD_STRING:		return QStringLiteral("LOAD_STRING");
	case Code::LOAD_LIST:		return QStringLiteral("LOAD_LIST");
	case Code::LOAD_NAME:		return QStringLiteral("LOAD_NAME");
	case Code::STORE_VAR:		return QStringLiteral("STORE_VAR");
	case Code::CREATE_OP:		return QStringLiteral("CREATE_OP");
	case Code::FORWARD:			return QStringLiteral("FORWARD");
	case Code::HALT:			return QStringLiteral("HALT");
	case Code::ADD:				return QStringLiteral("ADD");
	case Code::INITORACCUMULATE:return QStringLiteral("INITORACCUMULATE");
	case Code::BACKWARD:		return QStringLiteral("BACKWARD");
	case Code::CREATE_LOSS:		return QStringLiteral("CREATE_LOSS");
	}
	return QStringLiteral("UNKNOWN");
}
