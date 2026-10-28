#pragma once

#include "Utils.h"
#include "TypeDefine.h"
#include "AstNode.h"
#include "Operator.h"
#include "LossFunction.h"
#include "MSELoss.h"
#include "CrossEntropyLoss.h"
#include "SGD.h"
#include "Optimizer.h"

enum class MType {
	Matrix, List, Int, String, Operator, Environment, None, LossFunction, Float, Bool,
	Optimizer, Frame, Dataset
};

class MObject
{
public:
	using pointer = QSharedPointer<MObject>;
public:
	MObject(MType type) : type(type) {}
	MType getType() { return type; }
	virtual ~MObject() = default;
public:
	virtual QVariant getValue() {
		throw std::runtime_error("the \"getValue\" hasn't been implemented");
	}
public:
	virtual pointer __iadd__(pointer other) {
		throw std::runtime_error("the \"__iadd__\" hasn't been implemented");
	}
	virtual pointer __forward__(pointer list) {
		throw std::runtime_error("the \"__forward__\" hasn't been implemented");
	}
	virtual pointer __backward__(pointer list) {
		throw std::runtime_error("the \"__backward__\" hasn't been implemented");
	}
	virtual pointer __getattribute__(const QString& name) {
		throw std::runtime_error("the \"__getattribute__\" hasn't been implemented");
	}
	virtual pointer __ne__(pointer right) const {
		throw std::runtime_error("the \"__ne__\" hasn't been implemented");
	}
	virtual pointer __and__(pointer right) const {
		throw std::runtime_error("the \"__and__\" hasn't been implemented");
	}
	virtual void __update__() {
		throw std::runtime_error("the \"__update__\" hasn't been implemented");
	}
private:
	MType type;
};

class ListObject;

class IntObject : public MObject
{
public:
	IntObject(int value) : MObject(MType::Int), value(value) {}
	virtual QVariant getValue() override { return value; }
private:
	int value;
};

class FloatObject : public MObject
{
public:
	FloatObject(double value) : MObject(MType::Float), value(value) {}
	virtual QVariant getValue() override { return value; }
private:
	double value;
};

class BoolObject : public MObject
{
public:
	BoolObject(bool value) : MObject(MType::Bool), value(value) {}
	virtual QVariant getValue() override { return value; }
	virtual pointer __ne__(pointer right) const override;
	virtual pointer __and__(pointer righ) const override;
private:
	bool value;
};

class StringObject : public MObject
{
public:
	StringObject(QString value) : MObject(MType::String), value(value) {}
	virtual QVariant getValue() override { return value; }
private:
	QString value;
};

class MatrixObject : public MObject
{
public:
	MatrixObject(size_t row, size_t col) : MObject(MType::Matrix), data(row, col) {}
	MatrixObject(const Matrix& m) : MObject(MType::Matrix), data(m) {}
	float* data_gpu() const {
		return data.data_gpu();
	}
	Matrix* matrix_ptr() { return &data; }
public:
	virtual pointer __iadd__(pointer other) override;
private:
	Matrix data;
};

class DatasetObject : public MObject
{
public:
	DatasetObject(size_t validsize, size_t batchsize, Matrix input, Matrix real);
	virtual ~DatasetObject();
public:
	virtual pointer __getattribute__(const QString& attrName) override;
private:
	pointer getValidSet();
	pointer getNextBatchSet();
private:
	Matrix input, real;
	size_t validsize, batchsize;
	size_t* randomlist;
	size_t batchptr;
};

class ListObject : public MObject
{
public:
	ListObject() : MObject(MType::List) {}
	ListObject(QVector<pointer>&& list) : MObject(MType::List), data(list) {}
	QVector<pointer>& getData() { return data; }
	void append(pointer obj) { data.append(obj); }
	pointer& operator[](size_t i) { return data[i]; }
private:
	QVector<pointer> data;
};

class OperatorObject : public MObject
{
public:
	OperatorObject(const QString& opName, StringIntHash&& configData);
	pointer getParams();
	virtual pointer __forward__(pointer list) override;
	virtual pointer __backward__(pointer list) override;
	QSharedPointer<Operator> getData() { return op; }
private:
	pointer forward(pointer list);
	pointer backward(pointer list);
	// backward类似
private:
	QSharedPointer<Operator> op;
};

class LossFunctionObject : public MObject
{
public:
	LossFunctionObject(const QString& lossName, const QString& outputName);
	virtual pointer __forward__(pointer list) override;
	virtual pointer __backward__(pointer list) override;
private:
	QSharedPointer<LossFunction> loss;
	QString outputName;
};

class OptimizerObject : public MObject
{
public:
	OptimizerObject(const QString& optimizerName);
	virtual void __update__() override;
	void addLayer(pointer op);
private:
	QSharedPointer<OptimizerBase> optimizer;
};

class NoneObject : public MObject
{
public:
	NoneObject() : MObject(MType::None) {}

	virtual pointer __ne__(pointer right) const override;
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