#pragma once

#include "qsharedpointer.h"
#include "qsharedpointer_impl.h"

template <typename T, typename... Args>
QSharedPointer<T> makeShared(Args&&... args) {
    return QSharedPointer<T>::create(std::forward<Args>(args)...);
}