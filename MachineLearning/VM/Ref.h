#pragma once
#include "MObject.h"
#include "Expr.h"
struct Ref
{
	using pointer = MObject::pointer;
	pointer obj;
	template <class T> T get() const { return obj->getValue().value<T>(); }
	template <class T> void set(T v) const {
		//static_assert(!std::is_same<T, Matrix>::value, "Matrix has no setValue semantics");
		obj->setValue(QVariant::fromValue(v));
	}
};

// 放在 Matrix 和 asMatrix 都可见之后
template <> inline Matrix Ref::get<Matrix>() const { return obj->asMatrix(); }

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