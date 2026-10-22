#pragma once

#include "AstNode.h"

enum class Code {
	LOAD_INT,		// [] -> [intObject]
	LOAD_STRING,	// [] -> [stringObject]
	LOAD_LIST,		// [obj1, obj2, obj3, 3] -> [listObject]
	LOAD_NAME,		// [] -> [object from environment]
	STORE_VAR,		// [obj] -> []
	CREATE_OP,		// [stringObject] -> [operatorObject]
	FORWARD,		// [listObject, operatorObject] -> [listObject]
	HALT
};

struct Instruction {
	Instruction(Code code, QVariant oprand = QVariant()) : code(code), oprand(oprand) {}
	Code code;
	QVariant oprand;
};

class Compiler
{
public:
	using APointer = ANode::APointer;
public:
	Compiler() {}
	void setAST(APointer ast) { this->ast = ast; }
	QVector<Instruction> compileAST(bool isforward = true) 
	{
		this->isForward = isforward;
		compileFunction(ast);
		compileBlock(ast);
		cache.push_back({ Code::HALT });
		return cache;
	}
private:
	void compileBlock(APointer block) {
		if (block->type != ANodeType::Block) throw;
		auto obj = (BlockANode*)(block.get());
		for (const auto& stmt : obj->statements) {
			compileStatement(stmt);
		}
	}
	void compileFunction(APointer block) {
		auto b = (BlockANode*)(block.get());
		for (const auto& s : b->statements) {
			if (s->type != ANodeType::OperatorDefine) continue;
			auto opDefine = (OperatorDefineANode*)(s.get());
			cache.push_back({ Code::LOAD_STRING, opDefine->opName });
			cache.push_back({ Code::CREATE_OP, QVariant::fromValue(opDefine->configData) });
			cache.push_back({ Code::STORE_VAR, opDefine->userName });
		}
	}
	void compileStatement(APointer statement) {
		auto type = statement->type;
		switch (type)
		{
		case ANodeType::Assignment: {
			auto obj = (AssignmentANode*)(statement.get());
			compileExpression(obj->right);
			if (obj->left->type != ANodeType::Variable) throw;
			auto left = (VariableANode*)(obj->left.get());
			cache.push_back({ Code::STORE_VAR, left->name });
			break;
		}
		default:
			throw;
		}
	}
	void compileExpression(APointer expr) {
		auto type = expr->type;
		switch (type)
		{
		case ANodeType::Variable: {
			auto obj = (VariableANode*)(expr.get());
			auto& name = obj->name;
			cache.push_back({ Code::LOAD_NAME, name });
			break;
		}
		case ANodeType::OperatorCall: {
			auto obj = (OperatorCallANode*)(expr.get());
			compileExpression(obj->list);
			cache.push_back({ Code::LOAD_NAME, obj->name });
			if (isForward)
				cache.push_back({ Code::FORWARD });
			break;
		}
		case ANodeType::List: {
			auto obj = (ListANode*)(expr.get());
			for (auto& p : obj->elements) {
				compileExpression(p);
			}
			cache.push_back({ Code::LOAD_INT, obj->elements.size() });
			cache.push_back({ Code::LOAD_LIST });
			break;
		}
		case ANodeType::OperatorDefine: {
			break;
		}
		default: {
			throw;
			break;
		}
		}
	}
private:
	APointer ast;
	QVector<Instruction> cache;
	bool isForward;
};

