#pragma once

#include "qsharedpointer.h"
#include<utility>

template <typename T, typename... Args>
QSharedPointer<T> makeShared(Args&&... args) {
    return QSharedPointer<T>::create(std::forward<Args>(args)...);
}