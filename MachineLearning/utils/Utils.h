#pragma once

#include "qsharedpointer.h"
#include <utility>
#include "stdexcept"

template <typename T, typename... Args>
QSharedPointer<T> makeShared(Args&&... args) {
    return QSharedPointer<T>::create(std::forward<Args>(args)...);
}
namespace naming {
    class NameBuilder
    {
    public:
        enum class Suffix {
            Grad, Loss, Real, None
        };
        QString suffixText(Suffix suffix) {
            switch (suffix)
            {
            case naming::NameBuilder::Suffix::Grad: return "_@grad";
            case naming::NameBuilder::Suffix::Loss: return "_@loss";
            case naming::NameBuilder::Suffix::Real: return "_@real";
            case naming::NameBuilder::Suffix::None: return "";
            default:
                break;
            }
            return QString("UNKNOWN");
        }
    public:
        static NameBuilder& instance() {
            static NameBuilder builder;
            return builder;
        }
        QString internel(const QString& basename, Suffix suffix = Suffix::None) {
            return QString("!%1%2").arg(basename).arg(suffixText(suffix));
        }
        bool endWith(const QString& name, Suffix suffix) {
            switch (suffix)
            {
            case naming::NameBuilder::Suffix::Grad: 
            case naming::NameBuilder::Suffix::Loss: 
            case naming::NameBuilder::Suffix::Real: {
                return name.endsWith(suffixText(suffix));
            }
            case naming::NameBuilder::Suffix::None: {
                bool result = 
                    !endWith(name, Suffix::Grad) && 
                    !endWith(name, Suffix::Loss) && 
                    !endWith(name, Suffix::Real);
                return result;
            }
            default:
                break;
            }
        }
        bool isInner(const QString& name) {
            return name.startsWith("!");
        }
        QString getBaseName(const QString& name) {
            if (!isInner(name))
                throw std::runtime_error("no inner name no basename"); // or return name
            if (endWith(name, Suffix::None)) {
                QString ret = name;
                ret.replace("!", "");
                return ret;
            }
            else {
                QString ret = name;
                ret.replace("!", "");
                ret.chop(6);
                return ret;
            }
        }
        bool isValid(const QString& name) {
            if (name.contains("!") || name.contains("@")) return false;
            return true;
        }
        ;
    private:
        NameBuilder() {}
        NameBuilder(const NameBuilder& other) = delete;
    };
    using Suffix = NameBuilder::Suffix;
    static QString internel(const QString& basename, NameBuilder::Suffix suffix) {
        return NameBuilder::instance().internel(basename, suffix);
    }
    static bool endWith(const QString& name, Suffix suffix) {
        return NameBuilder::instance().endWith(name, suffix);
    }
    static bool isInner(const QString& name) {
        return NameBuilder::instance().isInner(name);
    }
    static QString getBasename(const QString& name) {
        return NameBuilder::instance().getBaseName(name);
    }
    static bool isValid(const QString& name) {
        return NameBuilder::instance().isValid(name);
    }
    static QString grad(const QString& basename) {
        return internel(basename, NameBuilder::Suffix::Grad);
    }
    static QString loss(const QString& basename) {
        return internel(basename, NameBuilder::Suffix::Loss);
    }
    static QString real(const QString& basename) {
        return internel(basename, NameBuilder::Suffix::Real);
    }
    static QString none(const QString& basename) {
        return internel(basename, NameBuilder::Suffix::None);
    }
    static bool isGrad(const QString& name) {
        return endWith(name, Suffix::Grad) && isInner(name);
    }
    static bool isLoss(const QString& name) {
        return endWith(name, Suffix::Loss) && isInner(name);
    }
    static bool isReal(const QString& name) {
        return endWith(name, Suffix::Real) && isInner(name);
    }
    static bool isNone(const QString& name) {
        return endWith(name, Suffix::None) && isInner(name);
    }
}
