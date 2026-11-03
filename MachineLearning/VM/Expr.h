#pragma once
#include "AstNode.h"
using namespace ast;
struct Expr {

	using APointer = ANode::APointer;
	APointer node;
	Expr(int v) : node(makeInt(v)) {}
	Expr(double v) : node(makeFloat(v)) {}
	Expr(APointer node) { this->node = node; }
	Expr operator+(const Expr& right) const {
		return { makeBinary(BinaryOp::ADD, node, right.node) };
	};
};


struct Var : Expr {
	Var(QString name) : Expr(makeVar(name)), name(name) {}
	QString name;
	APointer operator=(const Expr& right) const {
		return makeAssign(name, right.node);
	}
	APointer operator+=(const Expr& right) const {
		return makeAssign(name, ((*this) + right).node);
	}
};

namespace naming {
	inline Var loss(const Var& o) { return Var(loss(o.name)); }
	inline Var real(const Var& o) { return Var(real(o.name)); }
	inline Var grad(const Var& o) { return Var(grad(o.name)); }
}