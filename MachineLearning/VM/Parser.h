#pragma once

#include <qsharedpointer.h>
#include "AstNode.h"
#include "qhash.h"
#include "qset.h"
#include "qstack.h"

enum class ParseMode
{
	Forward, Backward, Update
};

class Parser
{
public:
	using APointer = QSharedPointer<ANode>;
public:
	Parser() {}
	void setData(const QPair<Graph, QHash<QString, GPointer>>& data);
	APointer parse(ParseMode mode);

	APointer parseForward();
private:
	APointer parseAssignment(int& idx, QVector<APointer>& statements, QVector<GPointer>& forwardStack);
	APointer parseExpression(int& idx, QVector<APointer>& statements, QVector<GPointer>& forwardStack);

	APointer parseOperatorDefines();

private:
	Graph graph;
	QHash<QString, GPointer> ops;
};

