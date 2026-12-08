find_package(Qt5 REQUIRED COMPONENTS Core)
set(CMAKE_AUTOMOC ON)

# ---------------------------------------------------------------------------
# 把除 main.cpp 之外的源码收进一个库，可执行文件只负责入口。
# 这样 TensorTest 也能链进来，端到端测建图和 VM，不用复制源列表。
# ---------------------------------------------------------------------------
set(ML_SOURCES
VM/Instruction.h
VM/Instruction.cpp
VM/Expr.h
VM/Ref.h
VM/FlowBuilder.h
VM/FlowBuilder.cpp
VM/Core.h
VM/Core.cpp
VM/AstNode.h
VM/Parser.h
VM/Parser.cpp
VM/AstNode.h
VM/AstNode.cpp
VM/Compiler.h
VM/Compiler.cpp
VM/MObject.h
VM/MObject.cpp
VM/Interpreter.h
VM/Interpreter.cpp
Graph/GNode.h
Graph/GNode.cpp
Graph/GraphContext.h
Graph/GraphContext.cpp
Operators/Operator.h
Operators/Operator.cpp
LossFunctions/CrossEntropyLoss.cpp
LossFunctions/CrossEntropyLoss.h
LossFunctions/LossFunction.cpp
LossFunctions/LossFunction.h
LossFunctions/MSELoss.cpp
LossFunctions/MSELoss.h
Optimizer/Optimizer.cpp
Optimizer/Optimizer.h
Optimizer/SGD.cpp
Optimizer/SGD.h
Optimizer/OptimizerConfig.h
Optimizer/OptimizerConfig.cpp
Model/Model.cpp
Model/Model.h
Model/FakeTensor.h
Model/FakeTensor.cpp
config/SuperParam.h
Dao/TableBuilder.h
Dao/TableBuilder.cpp
Dao/DataReader.cpp
Dao/DataReader.h
Dao/DataReader_CIFAR.h
Dao/DataReader_CIFAR.cpp
Dao/LMDatasetGenerator.h
Dao/LMDatasetGenerator.cpp
utils/Utils.cpp
utils/Utils.h
utils/Matrix.h
)

add_library(MachineLearningLib STATIC ${ML_SOURCES})

# PUBLIC：TensorTest 链接本库后自动拿到这些路径和依赖，不用再抄一遍。
target_include_directories(MachineLearningLib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/Layers
    ${CMAKE_CURRENT_SOURCE_DIR}/LossFunctions
    ${CMAKE_CURRENT_SOURCE_DIR}/Optimizer
    ${CMAKE_CURRENT_SOURCE_DIR}/Model
    ${CMAKE_CURRENT_SOURCE_DIR}/config
    ${CMAKE_CURRENT_SOURCE_DIR}/Dao
    ${CMAKE_CURRENT_SOURCE_DIR}/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/Operators
    ${CMAKE_CURRENT_SOURCE_DIR}/Graph
    ${CMAKE_CURRENT_SOURCE_DIR}/VM
)

target_link_libraries(MachineLearningLib PUBLIC Tensor Qt5::Core)

add_executable(MachineLearning src/main.cpp)
target_link_libraries(MachineLearning PRIVATE MachineLearningLib)
