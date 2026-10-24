#pragma once

#include <qsharedpointer.h>
#include <algorithm>
#include "AstNode.h"
#include "qhash.h"
#include "qset.h"
#include "qstack.h"

struct AstList
{
	using APointer = ANode::APointer;
	AstList() : define(nullptr), forward(nullptr), backward(nullptr), update(nullptr) {}
	APointer define;	// operator define
	APointer forward;	// forward + loss forward
	APointer backward;	// loss backwad + backward
	APointer update;
};

class Parser
{
public:
	using APointer = QSharedPointer<ANode>;
public:
	Parser() {}
	void setData(const QPair<Graph, QHash<QString, GPointer>>& data,
		const QString& lossName, const QString& optName);
	AstList parse();

	void parseForwardAndBackward(AstList& astlist);

private:
	QVector<GPointer> generateOpList();
	QVector<APointer> parseLoss(bool isForward);

	APointer parseOperatorDefines();
	APointer parseLossFuntionDefine();

private:
	Graph graph;
	QHash<QString, GPointer> ops;
	QString lossName; // 未来再添加config，现在不需要
	QString optimizerName;
};



