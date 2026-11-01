#pragma once

#include <qsharedpointer.h>
#include <algorithm>
#include "AstNode.h"
#include "qhash.h"
#include "qset.h"
#include "qstack.h"

class Parser
{
public:

public:
	using APointer = QSharedPointer<ANode>;
public:
	Parser() : epochs(1) {}
	void setData(
		const QPair<Graph, QHash<QString, GPointer>>& data,
		const QString& optName,
		const QHash<QString, QString>& lossConfig, size_t epochs, const QStringList& portNameList,
		const QHash<InsertPoint, APointer>& insertHooks);
	APointer parse();

	void makePipeLine();

	TemplateHandle makePridectTemplate();
	TemplateHandle makeTrainTemplate();

private:
	void parseForwardAndBackward(AstList& astlist, bool isLoss = true);

	QVector<GPointer> generateOpList();
	QVector<APointer> parseLoss(bool isForward);

	QVector<APointer> parseOperatorDefines();
	QVector<APointer> parseLossFuntionDefine();
	APointer parseOptimizerDefine();

	APointer makeInnerLoop(QSharedPointer<QHash<QString, APointer>> hook);

public:
	static APointer makeOneLeftAssign(const QString& name, APointer right);
	static APointer makeSimpleAttrNode(const QString& callerName, const QString& attributeName);
	static APointer makeObservePoint(const QStringList& stringlist);
private:
	Graph graph;
	QHash<QString, GPointer> ops;
	QHash<QString, QString> lossConfig;
	QString optimizerName;
	size_t epochs;
	QStringList portNameList;
	QHash<InsertPoint, APointer> hooks;
	QVector<APointer> pipeline;
};



