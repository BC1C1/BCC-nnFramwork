#pragma once
#include "AstNode.h"
using namespace ast;
struct Expr {

	using APointer = ANode::APointer;
	APointer node;
	Expr(int v) : node(makeInt(v)) {}
	Expr(double v) : node(makeFloat(v)) {}
	Expr(APointer node) { this->node = node; }
	operator APointer() const {
		return node;
	}
	Expr operator+(const Expr& right) const {
		return { makeBinary(BinaryOp::ADD, node, right.node) };
	};
	Expr operator!=(const Expr& right) const {
		return { makeBinary(BinaryOp::NE, node, right.node) };
	}
	Expr operator*(const Expr& right) const {
		return { makeBinary(BinaryOp::MUL, node, right.node) };
	}
	Expr operator-(const Expr& right) const {
		return { makeBinary(BinaryOp::SUB, node, right.node) };
	}
	Expr operator>(const Expr& right) const {
		return { makeBinary(BinaryOp::GT, node, right.node) };
	}
	Expr operator/(const Expr& right) const {
		return { makeBinary(BinaryOp::DIV, node, right.node) };
	}
	Expr attr(const QString& attrName) const {
		return { makeAttr(node, attrName) };
	}
	APointer operator=(const Expr& right) const {
		auto type = node->type;
		if (type != ANodeType::Variable && type != ANodeType::Attribute && type != ANodeType::Index) {
			QString errMsg = node->toJson()["type"].toString() + "cannot be leftValue";
			throw std::runtime_error(errMsg.toStdString());
		}
		return makeAssign(node, right);
	}
};


struct Var : Expr {
	Var(QString name) : Expr(makeVar(name)), name(name) {}
	QString name;
	APointer operator=(const Expr& right) const {
		return makeAssign(name, right.node);
	}
	APointer operator=(const Var& right) const {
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