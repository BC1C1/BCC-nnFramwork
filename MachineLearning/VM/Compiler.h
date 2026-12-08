#pragma once

#include "AstNode.h"
#include "Instruction.h"

class Compiler
{
public:
	using APointer = ANode::APointer;
public:
	Compiler() {}
	void setAST(APointer ast) { this->ast = ast; }
	QVector<Instruction> compileAST() 
	{
		compileDefines(ast);
		compileBlock(ast);
		cache.push_back({ Code::HALT });
		return cache;
	}
	void clear() { cache.clear(); }
	QVector<Instruction> getCodes() { return cache; }
private:
	void compileBlock(APointer block) {
		if (block->type != ANodeType::Block) throw;
		auto obj = (BlockANode*)(block.get());
		for (const auto& stmt : obj->statements) {
			compileStatement(stmt);
		}
	}
	void compileDefines(APointer block) {
		assert(block->type == ANodeType::Block);
		auto b = (BlockANode*)(block.get());
		for (const auto& s : b->statements) {
			if (s->type == ANodeType::OperatorDefine) {
				auto opDefine = (OperatorDefineANode*)(s.get());
				auto& config = opDefine->configData;
				config.insert("username", opDefine->userName);
				cache.push_back({ Code::LOAD_STRING, opDefine->opName });
				cache.push_back({ Code::CREATE_OP, QVariant::fromValue(opDefine->configData) });
				cache.push_back({ Code::STORE_VAR, opDefine->userName });
			}
			else if (s->type == ANodeType::LossDefine) {
				auto lossDefine = (LossFuntionDefineANode*)(s.get());
				auto& outputName = lossDefine->config["outputName"];
				cache.push_back({ Code::LOAD_STRING, lossDefine->lossName });
				cache.push_back({ Code::CREATE_LOSS, QVariant::fromValue(lossDefine->config)});
				cache.push_back({ Code::STORE_VAR, outputName.toString() + lossDefine->lossName});
			}
			else if (s->type == ANodeType::OptimizerDefine) {
				auto optimizerDefine = (OptimizerDefineANode*)(s.get());
				cache.push_back({ Code::LOAD_STRING, optimizerDefine->optimizerName });
				cache.push_back({ Code::CREATE_OPTIMIZER, QVariant::fromValue(optimizerDefine->optimizerConfig) });
				cache.push_back({ Code::STORE_VAR, optimizerDefine->optimizerName });
			}
		}
	}
	void compileStatement(APointer statement) {
		auto type = statement->type;
		switch (type)
		{
		case ANodeType::Assignment: {
			auto obj = (AssignmentANode*)(statement.get());
			compileExpression(obj->right);
			assert(obj->left->type == ANodeType::List);
			auto listObj = (ListANode*)(obj->left.get());
			auto& vars = listObj->elements;
			if (obj->isNeedToUnpack)
				// 只是插入，防止变量不够用，默认不展开，按需展开
				cache.push_back({ Code::UNPACK, vars.size() });	
			// 左边一直展开
			for (size_t i = vars.size(); i-- > 0;) {
				auto var = vars[i];
				auto type = var->type;
				switch (type)
				{
				case ANodeType::Variable: {
					auto varobj = (VariableANode*)(var.get());
					cache.push_back({ Code::STORE_VAR, varobj->name });
					break;
				}
				case ANodeType::Attribute: {
					// 值已经在栈上
					auto attrobj = (AttributeANode*)(var.get());
					compileExpression(attrobj->caller);
					cache.push_back({ Code::STORE_ATTR, attrobj->attributeName });
					break;
				}
				default: {
					throw std::runtime_error("invalid left value");
					break;
				}
				}
			}
			break;
		}
		case ANodeType::InitOrAccumulate: {
			auto obj = (InitOrAccumulateANode*)(statement.get());
			compileExpression(obj->right);
			assert(obj->left->type == ANodeType::List);
			auto listObj = (ListANode*)(obj->left.get());
			auto& vars = listObj->elements;
			if (obj->isNeedToUnpack)
				cache.push_back({ Code::UNPACK, vars.size()});
			for (size_t i = vars.size(); i-- > 0;) {
				assert(vars[i]->type == ANodeType::Variable);
				auto var = (VariableANode*)(vars[i].get());
				cache.push_back({ Code::INITORACCUMULATE, var->name });
			}
			break;
		}
		case ANodeType::If: {
			auto obj = (IfANode*)(statement.get());
			compileExpression(obj->condition);
			auto wantBlockEndIdx = cache.size();
			cache.push_back({ Code::JUMP_IF_FALSE });
			compileBlock(obj->block);
			auto wantFinalIdx = cache.size();
			cache.push_back({ Code::JUMP });
			cache[wantBlockEndIdx].operand = cache.size();
			if (obj->elseBlock) {
				compileBlock(obj->elseBlock);
			}
			cache[wantFinalIdx].operand = cache.size();
			break;
		}
		case ANodeType::While: {
			auto obj = (WhileANode*)(statement.get());
			auto beginIndex = cache.size();
			cache.push_back({ Code::LOAD_INT });
			auto endIndex = cache.size();
			cache.push_back({ Code::LOAD_INT });
			cache.push_back({ Code::MAKE_WHILE });
			auto loopBegin = cache.size();
			cache[beginIndex].operand = loopBegin;
			compileExpression(obj->condition);
			auto conditionIndex = cache.size();	
			cache.push_back({ Code::JUMP_IF_FALSE });
			compileBlock(obj->block); 
			cache.push_back({ Code::JUMP, loopBegin });
			auto loopEnd = cache.size();
			cache[endIndex].operand = loopEnd;
			cache[conditionIndex].operand = loopEnd;
			cache.push_back({ Code::WHILE_END });
			break;
		}
		case ANodeType::For: {
			auto obj = (ForANode*)(statement.get());
			compileBlock(obj->init);
			compileStatement(obj->whileNode);
			break;
		}
		case ANodeType::ToUndefine: {
			auto obj = (ToUndefineANode*)(statement.get());
			cache.push_back({ Code::TOUNDEFINE, obj->varName });
			break;
		}
		case ANodeType::OptimizerCall: {
			auto obj = (OptimizerCallANode*)(statement.get());
			cache.push_back({ Code::LOAD_NAME, obj->optimizerName });
			cache.push_back({ Code::UPDATE });
			break;
		}
		case ANodeType::Observe: {
			auto obj = (ObserveANode*)(statement.get());
			auto& id = obj->id;
			cache.push_back({ Code::LOAD_STRING, id });
			cache.push_back({ Code::OBSERVE, obj->stringlist });
			break;
		}
		case ANodeType::OperatorDefine: {
			break;
		}
		case ANodeType::LossDefine: {
			break;
		}
		case ANodeType::OptimizerDefine: {
			break;
		}
		default: {
			compileExpression(statement);
			cache.push_back({ Code::POP });
			break;
		}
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
			auto isForward = obj->isForward;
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
			compileExpression(listObj);
			assert(obj->pred->type == ANodeType::Variable);
			auto outputName = ((VariableANode*)(obj->pred.get()))->name;
			cache.push_back({ Code::LOAD_NAME, outputName + obj->lossName }); // 和上面呼应
			auto isForward = obj->isForward;
			if (isForward)
				cache.push_back({ Code::FORWARD });
			else
				cache.push_back({ Code::BACKWARD });
			break;
		}
		case ANodeType::Attribute: {
			auto obj = (AttributeANode*)(expr.get());
			compileExpression(obj->caller);
			cache.push_back({ Code::LOAD_ATTR, obj->attributeName });
			break;
		}
		case ANodeType::Index: {
			auto obj = (IndexANode*)(expr.get());
			compileExpression(obj->expression);
			compileExpression(obj->caller);
			cache.push_back({ Code::LOAD_INDEX });
			break;
		}
		case ANodeType::Binary: {
			auto obj = (Binary*)(expr.get());
			auto opType = obj->op;
			compileExpression(obj->left);
			compileExpression(obj->right);
			switch (opType)
			{
			case BinaryOp::NE:  { cache.push_back({ Code::NE  }); break; }
			case BinaryOp::LE:	{ cache.push_back({ Code::LE  }); break; }
			case BinaryOp::GT:	{ cache.push_back({ Code::GT  }); break; }
			case BinaryOp::AND: { cache.push_back({ Code::AND }); break; }
			case BinaryOp::ADD: { cache.push_back({ Code::ADD }); break; }
			case BinaryOp::MUL: { cache.push_back({ Code::MUL }); break; }
			case BinaryOp::SUB: { cache.push_back({ Code::SUB }); break; }
			case BinaryOp::DIV: { cache.push_back({ Code::DIV }); break; }
			default: {
				throw std::runtime_error("unknown binary operator");
			}
			}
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
		case ANodeType::None: {
			cache.push_back({ Code::LOAD_NONE });
			break;
		}
		case ANodeType::Int: {
			auto obj = (IntANode*)(expr.get());
			cache.push_back({ Code::LOAD_INT, obj->value });
			break;
		}
		case ANodeType::Float: {
			auto obj = (FloatANode*)(expr.get());
			cache.push_back({ Code::LOAD_FLOAT, obj->value });
			break;
		}
		case ANodeType::String: {
			auto obj = (StringANode*)(expr.get());
			cache.push_back({ Code::LOAD_STRING, obj->value });
			break;
		}
		case ANodeType::Bool: {
			auto obj = (BoolANode*)(expr.get());
			cache.push_back({ Code::LOAD_BOOL, obj->value });
			break;
		}
		case ANodeType::Call: {
			auto obj = (CallANode*)(expr.get());
			if (obj->caller->type == ANodeType::Attribute) {
				auto attr = (AttributeANode*)(obj->caller.get());
				compileExpression(attr->caller);
			}
			else cache.push_back({ Code::LOAD_NONE });
			compileExpression(obj->caller);
			compileExpression(obj->params);
			cache.push_back({ Code::CALL });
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
};

