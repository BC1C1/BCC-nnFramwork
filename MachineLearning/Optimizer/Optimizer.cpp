#include "Optimizer.h"

Optimizer::Optimizer(const QVariantHash& config) : t(0) {
	learning_rate = config["lr"].toDouble();
	b1 = config["beta1"].toFloat();
	b2 = config["beta2"].toFloat();
	epsilon = config["eps"].toFloat();
	weight_decay = config["wd"].toFloat();
}

void Optimizer::step()
{
	t++;
	float inv_bc1 = 1.0f / (1.0f - powf(b1, (float)t));
	float inv_bc2 = 1.0f / (1.0f - powf(b2, (float)t));
	for (const auto& l : layers) {
		auto params = l->getParams();
		// 通用
		for (const auto& ps : params) {
			auto& w = *ps.w;
			auto& g = *ps.g;
			auto& m = *ps.m;
			auto& v = *ps.v;
			auto type = ps.type;
			assert(w.rows() == g.rows());
			assert(w.rows() == m.rows());
			assert(w.rows() == v.rows());
			assert(w.cols() == g.cols());
			assert(w.cols() == m.cols());
			assert(w.cols() == v.cols());
			switch (type)
			{
			case OptimizerConfig::ADAM: {
				launchAdamUpdateKernel(w.data_gpu(), g.data_gpu(), m.data_gpu(), v.data_gpu(), w.size(),
					learning_rate, b1, b2, epsilon, t, inv_bc1, inv_bc2);
				break;
			}
			case OptimizerConfig::ADAMW: {
				launchAdamWUpdateKernel(w.data_gpu(), g.data_gpu(), m.data_gpu(), v.data_gpu(), w.size(),
					learning_rate, b1, b2, epsilon, t, inv_bc1, inv_bc2, weight_decay);
				break;
			}
			default:
				throw std::runtime_error("no type for params");
			}
		}
	}
}

void Optimizer::addLayer(QSharedPointer<Operator> layer)
{
	layers.push_back(layer);
}
