#include "tablebuilder.h"
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTextStream>
#include "iostream"

namespace {

    QString stripLineEnd(const QString& s)
    {
        QString t = s;
        while (t.endsWith(QLatin1Char('\n')) || t.endsWith(QLatin1Char('\r')))
            t.chop(1);
        return t;
    }

    QStringList parseCsvLine(const QString& line, QChar sep)
    {
        QStringList fields;
        QString cur;
        bool inQuotes = false;
        for (int i = 0; i < line.size(); ++i) {
            const QChar c = line.at(i);
            if (inQuotes) {
                if (c == QLatin1Char('"')) {
                    if (i + 1 < line.size() && line.at(i + 1) == QLatin1Char('"')) {
                        cur.append(QLatin1Char('"'));
                        ++i;
                    }
                    else {
                        inQuotes = false;
                    }
                }
                else {
                    cur.append(c);
                }
            }
            else {
                if (c == QLatin1Char('"') && cur.isEmpty())
                    inQuotes = true;
                else if (c == sep) {
                    fields.append(cur);
                    cur.clear();
                }
                else {
                    cur.append(c);
                }
            }
        }
        fields.append(cur);
        return fields;
    }

    QString escapeCsvField(const QString& s, QChar sep)
    {
        if (!s.contains(sep) && !s.contains(QLatin1Char('"'))
            && !s.contains(QLatin1Char('\n')) && !s.contains(QLatin1Char('\r')))
            return s;
        QString escaped = s;
        escaped.replace(QLatin1Char('"'), QLatin1String("\"\""));
        return QLatin1Char('"') + escaped + QLatin1Char('"');
    }

    void writeRow(QTextStream& ts, const QStringList& row, QChar sep)
    {
        QStringList cells;
        cells.reserve(row.size());
        for (const QString& cell : row)
            cells << escapeCsvField(cell, sep);
        ts << cells.join(sep) << QLatin1Char('\n');
    }

} // namespace

TableBuilder::TableBuilder(QChar fieldSep)
    : m_sep(fieldSep)
{
}

void TableBuilder::setHeader(const QStringList& header) { m_header = header; }
void TableBuilder::setFieldSeparator(QChar sep) { m_sep = sep; }

std::function<void(const QString&)> TableBuilder::listen(const QString& targetFilePath)
{
    m_path = targetFilePath;
    m_pending = 0;
    return [this](const QString& line) {
        m_buffer.append(parseCsvLine(stripLineEnd(line), m_sep));
        if (m_flushThreshold > 0 && ++m_pending >= m_flushThreshold) {
            m_pending = 0;
            appendBufferToFile(nullptr);
        }
        };
}

std::function<void(const QStringList&)> TableBuilder::listenRow(const QString& targetFilePath)
{
    m_path = targetFilePath;
    m_pending = 0;
    return [this](const QStringList& row) {
        m_buffer.append(row);
        if (m_flushThreshold > 0 && ++m_pending >= m_flushThreshold) {
            m_pending = 0;
            appendBufferToFile(nullptr);
        }
        };
}

QString TableBuilder::checkTarget() const
{
    if (m_path.isEmpty())
        return QStringLiteral("target path is empty");
    const QFileInfo fi(m_path);
    const QDir dir = fi.absoluteDir();
    if (!dir.exists())
        return QStringLiteral("directory does not exist: %1").arg(dir.absolutePath());
    if (fi.exists() && !fi.isFile())
        return QStringLiteral("target exists but is not a regular file: %1").arg(m_path);
    return QString();
}

bool TableBuilder::appendBufferToFile(QString* error)
{
    if (m_path.isEmpty()) {
        if (error) *error = QStringLiteral("target path is empty");
        return false;
    }

    const QFileInfo fi(m_path);
    const QDir dir = fi.absoluteDir();
    if (!dir.exists()) {
        if (error) *error = QStringLiteral("directory does not exist: %1").arg(dir.absolutePath());
        return false;
    }
    if (fi.exists() && !fi.isFile()) {
        if (error) *error = QStringLiteral("target exists but is not a regular file: %1").arg(m_path);
        return false;
    }

    // 没数据：文件在就什么都不做，不在就不创建空文件
    if (m_buffer.isEmpty())
        return true;

    const bool fileExists = fi.exists();
    const bool needHeader = !fileExists || fi.size() == 0;

    QFile file(m_path);
    const QIODevice::OpenMode mode = fileExists
        ? (QIODevice::WriteOnly | QIODevice::Append)
        : (QIODevice::WriteOnly | QIODevice::Truncate);
    if (!file.open(mode)) {
        if (error) *error = file.errorString();
        return false;
    }

    QTextStream ts(&file);
    ts.setCodec("UTF-8");

    if (needHeader) {
        ts << QChar(0xFEFF);
        if (!m_header.isEmpty())
            writeRow(ts, m_header, m_sep);
    }
    for (const QStringList& row : m_buffer)
        writeRow(ts, row, m_sep);

    ts.flush();
    file.close();
    m_buffer.clear();
    return true;
}

bool TableBuilder::save(QString* error)
{
    auto ret = appendBufferToFile(error);
    std::cout << "finished" << std::endl;
    return ret;
}