#pragma once
#include "qobject.h"
#include "qmetaobject.h"
#include "vector"
class ParamInitType : public QObject {
	Q_OBJECT
public:
	enum class OptimizerConfig {
		ADAM, ADAMW
	};
	Q_ENUM(OptimizerConfig);
	enum class InitType {
		Zero, One, Randn, UNKNOWN
	};
	struct InitConfig {
		InitType type = InitType::UNKNOWN;
		double scale = 1.0f;
	};
};

using OptimizerConfig = ParamInitType::OptimizerConfig;
using InitConfig = ParamInitType::InitConfig;
using InitType = ParamInitType::InitType;
Q_DECLARE_METATYPE(InitConfig);

struct ParamInitConfig {
	std::vector<size_t> shape;
	InitConfig config;
};

Q_DECLARE_METATYPE(ParamInitConfig);
