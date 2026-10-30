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
	using APointer = QSharedPointer<ANode>;
public:
	Parser() : epochs(1) {}
	void setData(
		const QPair<Graph, QHash<QString, GPointer>>& data,
		const QString& optName,
		const QHash<QString, QString>& lossConfig, size_t epochs, const QStringList& portNameList);
	APointer parse();

	void parseForwardAndBackward(AstList& astlist);

private:
	QVector<GPointer> generateOpList();
	QVector<APointer> parseLoss(bool isForward);

	APointer parseOperatorDefines();
	QVector<APointer> parseLossFuntionDefine();
	APointer parseOptimizerDefine();

	APointer makeInnerLoop(AstList& astlist, bool isTrain = true);
	APointer makeOuterLoop(AstList& astlist, bool isTrain = true);

private:
	Graph graph;
	QHash<QString, GPointer> ops;
	QHash<QString, QString> lossConfig;
	QString optimizerName;
	size_t epochs;
	QStringList portNameList;
};



