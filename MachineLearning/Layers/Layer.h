#pragma once

#include <vector>

#include "GNode.h"
#include "Utils.h"

class Layer
{
public:
	virtual GPointer forward(GPointer x) = 0;
	/*virtual GPointer backward(GPointer grad) = 0;*/

	virtual ~Layer() = default;
};

