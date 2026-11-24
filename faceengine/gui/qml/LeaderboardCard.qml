import QtQuick
import "."

// Today's top three for phone time, couch time and fridge visits (svc.board, refreshed every 30 s).
Rectangle {
    id: lb
    property string title: "Today"
    readonly property var b: svc.board
    signal openPerson(int ident)
    height: col.implicitHeight + 24
    radius: 10
    color: Theme.group

    readonly property var boards: [
        { k: "phone_minutes", t: "Phone time", i: "bolt" },
        { k: "couch_hours", t: "On the couch", i: "couch" },
        { k: "fridge_visits", t: "Fridge visits", i: "fridge" }
    ]

    Column {
        id: col
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 12
        spacing: 8
        Text {
            text: lb.title
            font.family: Theme.font; font.pixelSize: 11; font.weight: Font.DemiBold
            color: Theme.tertiary
        }
        Repeater {
            model: lb.boards
            delegate: Column {
                width: col.width
                spacing: 3
                readonly property var rows: (lb.b && lb.b[modelData.k]) ? lb.b[modelData.k] : []
                Row {
                    spacing: 6
                    Icon { name: modelData.i; size: 13; stroke: 1.8; color: Theme.secondary; anchors.verticalCenter: parent.verticalCenter }
                    Text {
                        text: modelData.t
                        font.family: Theme.font; font.pixelSize: 12; font.weight: Font.DemiBold
                        color: Theme.text
                    }
                }
                Text {
                    visible: parent.rows.length === 0
                    leftPadding: 19
                    text: lb.b && lb.b.ready ? "Nobody yet today" : "Loading…"
                    font.family: Theme.font; font.pixelSize: 11
                    color: Theme.tertiary
                }
                Repeater {
                    model: parent.rows
                    delegate: Item {
                        width: col.width
                        height: 24
                        Text {
                            id: rank
                            x: 2
                            width: 14
                            anchors.verticalCenter: parent.verticalCenter
                            text: index + 1
                            font.family: Theme.font; font.pixelSize: 11; font.weight: Font.DemiBold
                            color: Theme.tertiary
                        }
                        Avatar {
                            id: av
                            anchors.left: rank.right
                            anchors.leftMargin: 3
                            anchors.verticalCenter: parent.verticalCenter
                            size: 22
                            tid: modelData.avatar || 0
                            name: modelData.name || "?"
                            tint: modelData.ident > 0 ? Theme.accent : Theme.gray
                        }
                        Text {
                            anchors.left: av.right
                            anchors.leftMargin: 8
                            anchors.right: val.left
                            anchors.rightMargin: 8
                            anchors.verticalCenter: parent.verticalCenter
                            elide: Text.ElideRight
                            text: modelData.name
                            font.family: Theme.font; font.pixelSize: 12
                            color: Theme.text
                        }
                        Text {
                            id: val
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            text: modelData.text
                            font.family: Theme.font; font.pixelSize: 12; font.weight: Font.Medium
                            font.features: { "tnum": 1 }
                            color: Theme.secondary
                        }
                        MouseArea {
                            anchors.fill: parent
                            enabled: modelData.ident > 0
                            cursorShape: Qt.PointingHandCursor
                            onClicked: lb.openPerson(modelData.ident)
                        }
                    }
                }
            }
        }
    }
}
