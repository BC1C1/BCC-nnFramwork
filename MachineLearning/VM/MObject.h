#pragma once

#include "Utils.h"
#include "TypeDefine.h"
#include "AstNode.h"
#include "Operator.h"

enum class MType {
	Matrix, List, Int, String, Operator, Environment, None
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
	virtual pointer __iadd__(pointer other) const {
		throw std::runtime_error("the \"__iadd__\" hasn't been implemented");
	}
private:
	MType type;
};

class IntObject : public MObject
{
public:
	IntObject(int value) : MObject(MType::Int), value(value) {}
	int getValue() const { return value; }
private:
	int value;
};

class StringObject : public MObject
{
public:
	StringObject(QString value) : MObject(MType::String), value(value) {}
	QString getValue() const { return value; }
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
	virtual pointer __iadd__(pointer other) const override;
private:
	Matrix data;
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
	pointer forward(pointer list);
	// backward类似
private:
	QSharedPointer<Operator> op;
};


class Environment : public MObject
{
public:
	Environment() : MObject(MType::Environment), parentEnvironment(nullptr) {}
	void setParentEnvir(pointer parent);
	pointer getObject(const QString& name);
	void assignHere(const QString& name, pointer object);
	bool find(const QString& name);
	;
private:
	QHash<QString, pointer> vars;
	pointer parentEnvironment;
};

class NoneObject : public MObject
{
public:
	NoneObject() : MObject(MType::None) {}
};
