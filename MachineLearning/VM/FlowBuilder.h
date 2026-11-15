#pragma once
#include "Parser.h" // 依赖AstNode，
#include "GNode.h"
#include "Expr.h"
#include "Ref.h"

enum class InsertPointForInnerTemplate
{
	init, before_phase1, before_phase2, before_body, after_phase1, after_phase2, after_body
};
using InsertPoint = InsertPointForInnerTemplate;
class FlowBuilder
{
public:
	using APointer = Parser::APointer;
	using HookTypePtr = QSharedPointer<QHash<int, APointer>>;
	using pointer = QSharedPointer<MObject>;
	using ObserveFunction = std::function<void(const RefTable&)>;
public:
	FlowBuilder(const GraphDataConfig& config) {
		parser.setData(config);
	}
	template <class E>
	void addStage(TemplateHandle<E> handle) { stages.append(handle.block); }
	void addStage(APointer block) { stages.append(block); }
	void addObserveFunc(const QString& id, ObserveFunction func) {
		auto iter = observes.find(id);
		if (iter != observes.end()) {
			QString errMsg = QString("duplicate observe id: ") + id;
			throw std::runtime_error(errMsg.toStdString());
		}
		observes[id] = func;
	}
	APointer integrate();
	QHash<QString, ObserveFunction> getObserves() { return observes; }

public:
	inline HookTypePtr createHook();
	template <class E>
	APointer makeInsertPoint(E key, HookTypePtr h) {
		(*h)[int(key)] = makeBlock();
		return makeShared<InsertPointANode>(int(key));
	}
	QString getOptimizerName() { return parser.getOptimizerName(); }
	APointer forward(); 
	APointer forwardNoLoss();
	APointer backward();	
	APointer makeBackwardNoLoss();
	APointer update();
	static APointer makeNextTrainBatch();
	APointer nextTrainBatch() { return makeNextTrainBatch(); }
	static APointer nextValidBatch();
	static APointer makeNextTestBatch();
	APointer nextTestBatch() { return makeNextTestBatch(); }
	static APointer resetTrainBatch();
	static APointer resetValidBatch();
	static APointer makeResetTestBatch();
	APointer resetTestBatch() { return makeResetTestBatch(); }
	QVector<APointer> updateAllDataset();
	QVector<APointer> clearAllGrads();
	static APointer observe(const QString& id, const QVector<Var>& obj);
	static APointer makeSetIsTrain(bool isTrain);
	APointer setTrain(bool isTrain) { return makeSetIsTrain(isTrain); }

	TemplateHandle<InsertPoint> makeTrainTemplate();
	TemplateHandle<InsertPoint> makePridictTemplate();
private:
	APointer makeInnerWhile(HookTypePtr hook);
private:
	Parser parser;
	QVector<APointer> stages;
	QHash<QString, ObserveFunction> observes;
};

QString keyName(InsertPointForInnerTemplate i);

namespace dsl::detail {
	template<class T>
	void push(QVector<APointer>& out, T&& x) {
		if constexpr (std::is_same_v<std::decay_t<T>, QVector<APointer>>) {
			out += x;
		}
		else {
			out.append(APointer(std::forward<T>(x)));
		}
	}
}

namespace dsl {
	template<class... S>
	APointer Seq(S&&... s) {
		QVector<APointer> v;
		(dsl::detail::push(v, std::forward<S>(s)), ...);
		return makeBlock(v);
	}

	class IfThen {
		APointer cond_, then_;
	public:
		IfThen(APointer c, APointer t) : cond_(std::move(c)), then_(std::move(t)) {}

		template<class... T>
		APointer Else(T&&... t) const {
			return makeIf(cond_, then_, Seq(std::forward<T>(t)...));
		}

		operator APointer() const { return makeIf(cond_, then_); }
	};

	class If {
		APointer cond_;
	public:
		explicit If(APointer c) : cond_(std::move(c)) {}

		template <class... T>
		IfThen Then(T&&... t) const {
			return IfThen(cond_, Seq(std::forward<T>(t)...));
		}
	};

	class While {
		APointer cond_;
	public:
		explicit While(APointer c) : cond_(std::move(c)) {}

		template <class... T>
		APointer Do(T&&... t) const {
			return makeWhile(cond_, Seq(std::forward<T>(t)...));
		}
	};

	template <class... T>
	APointer call(const QString& name, T&&... args) {
		return makeCall(name, { APointer(std::forward<T>(args))... });
	}

	template <class... T>
	APointer observe(const QString& name, T&&... vars) {
		return FlowBuilder::observe(name, { APointer(std::forward<T>(vars))... });
	}
}



