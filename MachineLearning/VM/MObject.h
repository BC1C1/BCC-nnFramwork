#pragma once

#include "Utils.h"
#include "TypeDefine.h"

enum class MType {
	Matrix, List, Int, String
};

class MObject
{
public:
	using pointer = QSharedPointer<MObject>;
public:
	MObject(MType type) : type(type) {}
	virtual ~MObject() = default;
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
	float* data_gpu() const {
		return data.data_gpu();
	}
private:
	Matrix data;
};

class ListObject : public MObject
{
public:
	ListObject() : MObject(MType::List) {}
	QVector<pointer>& getData() { return data; }
	void append(pointer obj) { data.append(obj); }
	pointer& operator[](size_t i) { return data[i]; }
private:
	QVector<pointer> data;
};

