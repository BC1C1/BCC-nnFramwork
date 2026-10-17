#pragma once

#include "AstNode.h"

enum class Code {
	LOAD_INT,
	LOAD_STRING,
	LOAD_LIST,
	LOAD_NAME,
	STORE_VAR,
	CREATE_OP,
	FORWARD
};

struct Instruction {
	Instruction(Code code, QVariant oprand = QVariant()) : code(code), oprand(oprand) {}
	Code code;
	QVariant oprand;
};

class Compiler
{
public:
	Compiler() {}
	void setAST(APointer ast) { this->ast = ast; }
	QVector<Instruction> compileAST(bool isforward = true) 
	{
		this->isForward = isforward;
		compileBlock(ast);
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
		case ANodeType::Operator: {
			auto obj = (OperatorANode*)(expr.get());
			compileExpression(obj->list);
			cache.push_back({ Code::LOAD_STRING, obj->name });
			cache.push_back({ Code::CREATE_OP, QVariant::fromValue(obj->configData) });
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

