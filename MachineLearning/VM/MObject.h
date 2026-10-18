#pragma once

#include "Utils.h"
#include "TypeDefine.h"
#include "AstNode.h"
#include "Operator.h"

enum class MType {
	Matrix, List, Int, String, Operator
};

class MObject
{
public:
	using pointer = QSharedPointer<MObject>;
public:
	MObject(MType type) : type(type) {}
	MType getType() { return type; }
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
	MatrixObject(const Matrix& m) : MObject(MType::Matrix), data(m) {}
	float* data_gpu() const {
		return data.data_gpu();
	}
	Matrix* matrix_ptr() { return &data; }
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
	OperatorObject(const QString& opName, StringIntHash&& configData) : MObject(MType::Operator) 
	{
		
	}
	pointer getParams() {
		
	}
	pointer forward(pointer list) {
		assert(list->getType() == MType::List);
		auto l = (ListObject*)(list.get());
		auto& data = l->getData();
		QVector<Matrix*> d;
		for (auto& p : l->getData()) {
			assert(p->getType() == MType::Matrix);
			d.append(((MatrixObject*)(p.get()))->matrix_ptr());
		}
		auto ret = op->forward(d);
		QVector<pointer> rlist;
		for (auto& r : ret)
			rlist.append(makeShared<MatrixObject>(r));
		return makeShared<ListObject>(std::move(rlist));
	}
	// backward类似
private:
	QSharedPointer<Operator> op;
};
