#pragma once

#include <QChar>
#include <QString>
#include <QStringList>
#include <QVector>
#include <functional>

class TableBuilder
{
public:
    explicit TableBuilder(QChar fieldSep = QLatin1Char(','));

    void setHeader(const QStringList& header);
    void setFieldSeparator(QChar sep);

    void setFlushThreshold(int n) { m_flushThreshold = n; }

    std::function<void(const QString&)> listen(const QString& targetFilePath);
    std::function<void(const QStringList&)> listenRow(const QString& targetFilePath);

    QString checkTarget() const;

    bool save(QString* error = nullptr);
    bool flush(QString* error = nullptr) { return save(error); }

    void clear() { m_buffer.clear(); m_pending = 0; }
    int rowCount() const { return m_buffer.size(); }

private:
    bool appendBufferToFile(QString* error);

    QChar m_sep;
    QString m_path;
    QStringList m_header;
    QVector<QStringList> m_buffer;
    int m_flushThreshold = 3;
    int m_pending = 0;
};