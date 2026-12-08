#pragma once

#include <qsharedpointer.h>
#include <algorithm>
#include "AstNode.h"
#include "qhash.h"
#include "qset.h"
#include "qstack.h"
#include "GNode.h"

class Parser
{
public:

public:
	using APointer = QSharedPointer<ANode>;
public:
	Parser() {}
	void setData(const GraphDataConfig& config);
	void parseForwardAndBackward(AstList& astlist, bool isLoss = true);
	QVector<APointer> parseAllDefines();
	QStringList getAllPortNames();
	QStringList getIntermediateVars();
	QString getOptimizerName() { return optimizerWithConfig.name; }

private:
	QVector<GPointer> generateOpList();
	QVector<APointer> parseLoss(bool isForward);
	QVector<APointer> parseLossFuntionDefine();
	APointer parseOptimizerDefine();

public:
	static APointer makeOneLeftAssign(const QString& name, APointer right);
	static APointer makeSimpleAttrNode(const QString& callerName, const QString& attributeName);

private:
	Graph graph;
	QHash<QString, GPointer> ops;
	QHash<QString, NameAndConfig> lossConfig;
	NameAndConfig optimizerWithConfig;
	QStringList portNameList;
	QVector<GPointer> oplistcache;
};



