#pragma once
#include "MObject.h"
#include "Expr.h"

template<class T> struct ObjectMaker;
template<> struct ObjectMaker<int> {
	static MObject::pointer make(int v) { return makeShared<IntObject>(v); }
};
template<> struct ObjectMaker<double> {
	static MObject::pointer make(double v) { return makeShared<FloatObject>(v); }
};
template<> struct ObjectMaker<QString> {
	static MObject::pointer make(const QString& v) { return makeShared<StringObject>(v); }
};
template<> struct ObjectMaker<bool> {
	static MObject::pointer make(bool v) { return makeShared<BoolObject>(v); }
};
template<> struct ObjectMaker<Matrix> {
	static MObject::pointer make(const Matrix& v) { return makeShared<MatrixObject>(v); }
};

struct Ref
{
	Ref() : name(""), envir(nullptr) {}
	Ref(const QString& name, QSharedPointer<Environment> envir) : name(name), envir(envir) {}
	using pointer = MObject::pointer;
	template <class T> T get() const { 
		auto obj = envir->getObject(name);
		return obj->getValue().value<T>();
	}
	template <class T> void set(T v) const {
		auto obj = ObjectMaker<T>::make(v);
		envir->assignHere(name, obj);
	}
	QSharedPointer<Environment> envir;
	QString name;
};

class RefTable
{
public:
	using pointer = MObject::pointer;
	Ref operator[](const Var& v) const { return table.value(v.name); }
	Ref operator[](const QString& n) const { return table.value(n); }
	Ref operator[](const char* n) const { return table.value(QString::fromUtf8(n)); }
	bool contains(const Var& v) const { return table.contains(v.name); }
	bool contains(const QString& n) const { return table.contains(n); }
	void insert(const QString& n, const Ref& r) { table.insert(n, r); }
private:
	QHash<QString, Ref> table;
};