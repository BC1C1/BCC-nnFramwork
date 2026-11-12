#pragma once

#include "Utils.h"
#include "Matrix.h"
#include "Operator.h"
#include "LossFunction.h"
#include "MSELoss.h"
#include "CrossEntropyLoss.h"
#include "SGD.h"
#include "Optimizer.h"
#include "qvariant.h"

enum class MType {
	Tensor, List, Int, String, Operator, Environment, None, LossFunction, Float, Bool,
	Optimizer, Frame, Dataset, Dict
};

class MObject
{
public:
	using pointer = QSharedPointer<MObject>;
	using StringIntHash = QHash<QString, int>;
public:
	MObject(MType type) : type(type) {}
	MType getType() { return type; }
	virtual ~MObject() = default;
public:
	virtual QVariant getValue() const {
		throw std::runtime_error("the \"getValue\" hasn't been implemented");
	}
	virtual void setValue(QVariant& data) {
		throw std::runtime_error("the \"setValue\" hasn't been implemented");
	}
public:
	virtual pointer __iadd__(const pointer& other) {
		throw std::runtime_error("the \"__iadd__\" hasn't been implemented");
	}
	virtual pointer __forward__(const pointer& list) {
		throw std::runtime_error("the \"__forward__\" hasn't been implemented");
	}
	virtual pointer __backward__(const pointer& list) {
		throw std::runtime_error("the \"__backward__\" hasn't been implemented");
	}
	virtual pointer __getattribute__(const QString& name) {
		throw std::runtime_error("the \"__getattribute__\" hasn't been implemented");
	}
	virtual void __setattribute__(const QString& name, const pointer& obj) {
		throw std::runtime_error("the \"__setattrubute__\" hasn't been implemented");
	}
	virtual pointer __ne__(const pointer& right) const {
		throw std::runtime_error("the \"__ne__\" hasn't been implemented");
	}
	virtual pointer __gt__(const pointer& right) const {
		throw std::runtime_error("the \"__gt__\" hasn't been implemented");
	}
	virtual pointer __and__(const pointer& right) const {
		throw std::runtime_error("the \"__and__\" hasn't been implemented");
	}
	virtual pointer __add__(const pointer& right) const {
		throw std::runtime_error("the \"__add__\" hasn't been implemented");
	}
	virtual pointer __eq__(const pointer& right) const {
		throw std::runtime_error("the \"__eq__\" hasn't been implemented");
	}
	virtual pointer __mul__(const pointer& right) const {
		throw std::runtime_error("the \"__mul__\" hasn't been implemented");
	}
	virtual pointer __lt__(const pointer& right) const {
		throw std::runtime_error("the \"__lt__\" hasn't been implemented");
	}
	virtual void __update__() {
		throw std::runtime_error("the \"__update__\" hasn't been implemented");
	}
	virtual pointer __getitem__(const pointer& index) const {
		throw std::runtime_error("the \"__getitem__\" hasn't been implemented");
	}
	virtual void __setitem__(const pointer& index, const pointer& obj) {
		throw std::runtime_error("the \"__setitem__\" hasn't been implemented");
	}
	virtual size_t __hash__(uint seed = 0) const {
		throw std::runtime_error("the \"__hash__\" hasn't been implemented");
	}

	virtual Tensor asTensor() const {
		throw std::runtime_error("the \"asTensor\" hasn't been implemented");
	}
	virtual double asDouble() const {
		throw std::runtime_error("the \"asDouble\" hasn't been implemented");
	}
	virtual int asInt() const {
		throw std::runtime_error("the \"asInt\" hasn't been implemented");
	}
	virtual bool asBool() const {
		throw std::runtime_error("the \"asBool\" hasn't been implemented");
	}

private:
	MType type;
};

class ListObject;
class DictObject;

class IntObject : public MObject
{
public:
	IntObject(int value) : MObject(MType::Int), value(value) {}
	virtual QVariant getValue() const override { return value; }
	virtual void setValue(QVariant& value) { this->value = value.toInt(); }
	virtual pointer __add__(const pointer& right) const override;
	virtual pointer __ne__(const pointer& right) const override;
	virtual pointer __gt__(const pointer& right) const override;
	virtual int asInt() const override;
	virtual double asDouble() const override;
private:
	int value;
};

class FloatObject : public MObject
{
public:
	FloatObject(double value) : MObject(MType::Float), value(value) {}
	virtual QVariant getValue() const override { return value; }
	virtual void setValue(QVariant& v) override;
	virtual pointer __iadd__(const pointer& right) override;
	virtual pointer __add__(const pointer& right) const override;
	virtual pointer __mul__(const pointer& right) const override;
	virtual pointer __gt__(const pointer& right) const override;
	virtual double asDouble() const override;
	virtual int asInt() const override;
private:
	double value;
};

class BoolObject : public MObject
{
public:
	BoolObject(bool value) : MObject(MType::Bool), value(value) {}
	virtual QVariant getValue() const override { return value; }
	virtual pointer __ne__(const pointer& right) const override;
	virtual pointer __and__(const pointer& righ) const override;
	virtual bool asBool() const override;
private:
	bool value;
};

class StringObject : public MObject
{
public:
	StringObject(QString value) : MObject(MType::String), value(value) {}
	virtual QVariant getValue() const override { return value; }
	virtual size_t __hash__(uint seed = 0) const override { return qHash(value); }
	virtual pointer __eq__(const pointer& r) const override;
private:
	QString value;
};

class TensorObject : public MObject
{
public:
	TensorObject(size_t row, size_t col) : MObject(MType::Tensor), data(row, col) {}
	TensorObject(const Tensor& m) : MObject(MType::Tensor), data(m) {}
	virtual QVariant getValue() const override {
		return QVariant::fromValue(data);
	}
	virtual void setValue(QVariant& data) override {
		this->data = data.value<Tensor>();
	}
	float* data_gpu() const {
		return data.data_gpu();
	}
	Tensor* tensor_ptr() { return &data; }
	virtual Tensor asTensor() const override {
		return data;
	}
public:
	virtual pointer __iadd__(const pointer& other) override;
private:
	Tensor data;
};

class DictObject : public MObject
{
public:
	DictObject();
	DictObject(QHash<pointer, pointer>&& other);
	DictObject(const QHash<pointer, pointer>& other);
	virtual pointer __getitem__(const pointer& index) const override;
	virtual void __setitem__(const pointer& index, const pointer& object) override;
	QList<pointer> keys() { return hashtable.keys(); }
	QList<pointer> values() { return hashtable.values(); }
	bool isEmpty() const { return hashtable.isEmpty(); }
	QHash<pointer, pointer>& data() { return hashtable; }
	virtual pointer __ne__(const pointer& other) const override;
private:
	QHash<pointer, pointer> hashtable;
};

class DatasetObject : public MObject
{
public:
	DatasetObject(size_t validsize, size_t batchsize, pointer dataset);
	virtual ~DatasetObject();
public:
	virtual pointer __getattribute__(const QString& attrName) override;
	void asTest();
private:
	pointer getNextValidBatch();
	pointer getNextBatchSet();
	void resetBatchPtr();
	void resetValidPtr();

private:
	QSharedPointer<DictObject> dataset;
	size_t N;
	size_t validsize, batchsize;
	size_t* randomlist;
	size_t batchptr;
	size_t validptr;
};

class ListObject : public MObject
{
public:
	ListObject() : MObject(MType::List) {}
	ListObject(QVector<pointer>&& list) : MObject(MType::List), data(std::move(list)) {}
	ListObject(const QVector<pointer>& list) : MObject(MType::List), data(list) {}
	QVector<pointer>& getData() { return data; }
	void append(pointer obj) { data.append(obj); }
	pointer& operator[](size_t i) { return data[i]; }
private:
	QVector<pointer> data;
};

class OperatorObject : public MObject
{
public:
	OperatorObject(const QString& opName, QVariantHash&& configData);
	//pointer getParams();
	virtual pointer __forward__(const pointer& list) override;
	virtual pointer __backward__(const pointer& list) override;
	QSharedPointer<Operator> getData() { return op; }
private:
	pointer forward(const pointer& list);
	pointer backward(const pointer& list);
private:
	QSharedPointer<Operator> op;
};

class LossFunctionObject : public MObject
{
public:
	LossFunctionObject(const QString& lossName, const QString& outputName);
	virtual pointer __forward__(const pointer& list) override;
	virtual pointer __backward__(const pointer& list) override;
private:
	QSharedPointer<LossFunction> loss;
	QString outputName;
};

class OptimizerObject : public MObject
{
public:
	OptimizerObject(const QString& optimizerName);
	virtual void __setattribute__(const QString& name, const pointer& obj) override;
	virtual pointer __getattribute__(const QString& name) override;
	virtual void __update__() override;
	void addLayer(pointer op);
private:
	QSharedPointer<OptimizerBase> optimizer;
};

class NoneObject : public MObject
{
public:
	NoneObject() : MObject(MType::None) {}

	virtual pointer __ne__(const pointer& right) const override;
};


class Environment : public MObject
{
public:
	Environment() : MObject(MType::Environment), parentEnvironment(nullptr) {}
	void setParentEnvir(pointer parent);
	pointer getObject(const QString& name);
	void assignHere(const QString& name, pointer object);
	bool find(const QString& name);
	void deleteVar(const QString& name);
	void clear() { vars.clear(); }
	;
private:
	QHash<QString, pointer> vars;
	pointer parentEnvironment;
};

class FrameObject : public MObject
{
public:
	enum class FrameType {
		WHILE
	};
public:
	FrameObject(FrameType type) : MObject(MType::Frame), frameType(type) {}
	void setBeginAndEndPC(size_t beginPC, size_t endPC) { this->beginPC = beginPC; this->endPC = endPC; }
	FrameType getFrameType() const { return frameType; }
	FrameType frameType;
	size_t beginPC;
	size_t endPC;
};
inline size_t qHash(const QSharedPointer<MObject>& key, uint seed = 0) {
	return key ? key->__hash__(seed) : 0;
}

inline bool operator==(const QSharedPointer<MObject>& lhs, const QSharedPointer<MObject>& rhs) {
	if (!lhs || !rhs) return !lhs && !rhs;
	return lhs->__eq__(rhs)->getValue().toBool();
}


