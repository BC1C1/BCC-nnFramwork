#pragma once

#include "AstNode.h"

enum class Code {
	LOAD_INT,			// [] -> [intObject]
	LOAD_STRING,		// [] -> [stringObject]
	LOAD_LIST,			// [obj1, obj2, obj3, 3] -> [listObject]
	LOAD_NAME,			// [] -> [object from environment]
	STORE_VAR,			// [obj] -> []
	CREATE_OP,			// [stringObject] -> [operatorObject]
	FORWARD,			// [listObject, operatorObject] -> [MatrixObj1, MatrixObj2 ...]
	BACKWARD,			// [listObject, operatorObject] -> [MatrixObj1, MatrixObj2 ...]
	ADD,				// [obj1, obj2] -> [obj_ret]
	INITORACCUMULATE,	// if operand is in environment, add in place, else assign. [obj] -> []
	CREATE_LOSS,		// [strobj(outputname), strobj(lossobj)] -> []
	HALT
};

QString CodeToQString(Code code);
struct Instruction {
	Instruction(Code code, QVariant operand = QVariant()) : code(code), operand(operand) {}
	Code code;
	QVariant operand;

	QString toString() const {
		QString codeStr = CodeToQString(this->code) + " ";
		if (this->operand.isValid() && !this->operand.isNull()) {
			return QString("%1 %2 ").arg(codeStr).arg(this->operand.toString());
		}
		return codeStr;
	}
};

class Compiler
{
public:
	using APointer = ANode::APointer;
public:
	Compiler() {}
	void setAST(const AstList& astlist) { this->astlist = astlist; }
	QVector<Instruction> compileAST() 
	{
		compileDefines(astlist.define);
		compileBlock(astlist.forward, true);
		compileBlock(astlist.backward, false);
		cache.push_back({ Code::HALT });
		return cache;
	}
	void clear() { cache.clear(); }
private:
	void compileBlock(APointer block, bool isForward) {
		if (block->type != ANodeType::Block) throw;
		auto obj = (BlockANode*)(block.get());
		for (const auto& stmt : obj->statements) {
			compileStatement(stmt, isForward);
		}
	}
	void compileDefines(APointer block) {
		assert(block->type == ANodeType::Block);
		auto b = (BlockANode*)(block.get());
		for (const auto& s : b->statements) {
			if (s->type == ANodeType::OperatorDefine) {
				auto opDefine = (OperatorDefineANode*)(s.get());
				cache.push_back({ Code::LOAD_STRING, opDefine->opName });
				cache.push_back({ Code::CREATE_OP, QVariant::fromValue(opDefine->configData) });
				cache.push_back({ Code::STORE_VAR, opDefine->userName });
			}
			else if (s->type == ANodeType::LossDefine) {
				auto lossDefine = (LossFuntionDefineANode*)(s.get());
				cache.push_back({ Code::LOAD_STRING, lossDefine->outputName });
				cache.push_back({ Code::LOAD_STRING, lossDefine->lossName });
				cache.push_back({ Code::CREATE_LOSS });
				cache.push_back({ Code::STORE_VAR, lossDefine->outputName + lossDefine->lossName });
				// 约定：环境中loss的名称=outputName+lossDefine，未来避免重名加防撞车尾缀"_!@#$%^&*"(滑稽)
			}
		}
	}
	void compileStatement(APointer statement, bool isForward) {
		auto type = statement->type;
		switch (type)
		{
		//case ANodeType::Assignment: {
		//	auto obj = (*)(statement.get());
		//	compileExpression(obj->right);
		//	assert(obj->left->type == ANodeType::List);
		//	auto listObj = (ListANode*)(obj->left.get());
		//	auto& vars = listObj->elements;
		//	for (size_t i = vars.size(); i-- > 0;) {
		//		assert(vars[i]->type == ANodeType::Variable);
		//		auto var = (VariableANode*)(vars[i].get());
		//		cache.push_back({ Code::STORE_VAR, var->name });
		//	}
		//	break;
		//}
		case ANodeType::InitOrAccumulate: {
			auto obj = (InitOrAccumulateANode*)(statement.get());
			compileExpression(obj->right, isForward);
			assert(obj->left->type == ANodeType::List);
			auto listObj = (ListANode*)(obj->left.get());
			auto& vars = listObj->elements;
			for (size_t i = vars.size(); i-- > 0;) {
				assert(vars[i]->type == ANodeType::Variable);
				auto var = (VariableANode*)(vars[i].get());
				cache.push_back({ Code::INITORACCUMULATE, var->name });
			}
			break;
		}
		case ANodeType::OperatorDefine: {
			break;
		}
		default: {
			compileExpression(statement, isForward);
			break;
		}
		}
	}
	void compileExpression(APointer expr, bool isForward) {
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
			compileExpression(obj->list, isForward);
			cache.push_back({ Code::LOAD_NAME, obj->name });
			if (isForward)
				cache.push_back({ Code::FORWARD });
			else
				cache.push_back({ Code::BACKWARD });
			break;
		}
		case ANodeType::LossCall: {
			auto obj = (LossFunctionCallANode*)(expr.get());
			QVector<APointer> list{ obj->pred, obj->real };
			auto listObj = makeShared<ListANode>(std::move(list));
			compileExpression(listObj, isForward);
			assert(obj->pred->type == ANodeType::Variable);
			auto outputName = ((VariableANode*)(obj->pred.get()))->name;
			cache.push_back({ Code::LOAD_NAME, outputName + obj->lossName }); // 和上面呼应
			if (isForward)
				cache.push_back({ Code::FORWARD });
			else
				cache.push_back({ Code::BACKWARD });
			break;
		}
		case ANodeType::List: {
			auto obj = (ListANode*)(expr.get());
			for (auto& p : obj->elements) {
				compileExpression(p, isForward);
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
	AstList astlist;
	QVector<Instruction> cache;
};

