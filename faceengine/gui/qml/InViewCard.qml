import QtQuick
import "."

Rectangle {
    id: card
    property var m
    property bool selected: false
    signal picked()
    signal openProfile()

    height: m.alive ? 62 : 0
    opacity: m.alive ? 1 : 0
    visible: height > 0.5
    Behavior on height { NumberAnimation { duration: 240; easing.type: Easing.OutCubic } }
    Behavior on opacity { NumberAnimation { duration: 200 } }
    radius: 10
    color: selected ? Theme.accentSoft : (ma.containsMouse ? Theme.cardHover : Theme.group)
    border.width: selected ? 1 : 0
    border.color: Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.5)
    Behavior on color { ColorAnimation { duration: Theme.fast } }

    Avatar {
        id: av
        x: 10
        anchors.verticalCenter: parent.verticalCenter
        size: 40
        tid: card.m.avatar
        name: card.m.known ? card.m.label : "?"
        tint: card.m.known ? card.m.color : Theme.gray
    }
    Column {
        anchors.left: av.right
        anchors.leftMargin: 10
        anchors.right: parent.right
        anchors.rightMargin: 12
        anchors.verticalCenter: parent.verticalCenter
        spacing: 3
        Text {
            width: parent.width
            text: card.m.label
            elide: Text.ElideRight
            font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
            color: Theme.text
        }
        Text {
            width: parent.width
            elide: Text.ElideRight
            text: card.m.sub
            font.family: Theme.font; font.pixelSize: 11
            color: card.m.source === "body" ? Theme.purple : Theme.secondary
        }
        Rectangle {   // confidence bar
            visible: card.m.known && card.m.source === "face" && !card.m.unnamed
            width: parent.width
            height: 3
            radius: 1.5
            color: Theme.separator
            Rectangle {
                width: parent.width * Math.min(1, Math.max(0, (card.m.conf - 0.2) / 0.7))
                height: parent.height
                radius: 1.5
                color: card.m.color
                Behavior on width { NumberAnimation { duration: 400; easing.type: Easing.OutCubic } }
            }
        }
    }
    MouseArea {
        id: ma
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: card.picked()
    }
}
