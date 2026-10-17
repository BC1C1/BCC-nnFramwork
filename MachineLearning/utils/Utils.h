#pragma once

#include "GNode.h"

template <typename T, typename... Args>
GPointer makeShared(Args&&... args) {
    return QSharedPointer<T>::create(std::forward<Args>(args)...);
}