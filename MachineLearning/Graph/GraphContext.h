#pragma once
#include "FakeTensor.h"

// 它只关心图，
class GraphContext {
public:
    FakeTensor makeInput(const QString& name);
    FakeTensor makeParam(const QString& name, const std::vector<size_t>& shape,
        InitConfig init, OptimizerConfig type);
    void addOutput(FakeTensor t, const QString& name);
    void registerOperator(GPointer node, const QString& name);
private:
    FakeTensor makeTensor(GPointer active);
public:
    Graph graph;
    QHash<QString, GPointer> layers;
    QHash<QString, ParamInitConfig> freeParamsInitConfig;
    QVector<GPointer> params;
};

